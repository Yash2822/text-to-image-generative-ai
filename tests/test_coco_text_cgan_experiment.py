from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from scripts.train_coco_text_cgan import build_models, save_sample_grid
from src.models.self_attention import SelfAttention2d


def test_baseline_and_attention_generator_share_initial_baseline_weights() -> None:
    baseline, _ = build_models(
        "baseline",
        latent_dim=16,
        text_embedding_dim=512,
        condition_dim=32,
        image_size=64,
        image_range="zero_one",
        base_channels=8,
        seed=42,
    )
    attention, _ = build_models(
        "attention",
        latent_dim=16,
        text_embedding_dim=512,
        condition_dim=32,
        image_size=64,
        image_range="zero_one",
        base_channels=8,
        seed=42,
    )

    baseline_state = baseline.state_dict()
    attention_state = attention.state_dict()
    for key, value in baseline_state.items():
        assert key in attention_state
        assert torch.equal(value, attention_state[key]), key

    assert isinstance(attention.self_attention, SelfAttention2d)


def test_baseline_and_attention_discriminator_share_feature_initialization() -> None:
    _, baseline = build_models(
        "baseline",
        latent_dim=16,
        text_embedding_dim=512,
        condition_dim=32,
        image_size=64,
        image_range="zero_one",
        base_channels=8,
        seed=42,
    )
    _, attention = build_models(
        "attention",
        latent_dim=16,
        text_embedding_dim=512,
        condition_dim=32,
        image_size=64,
        image_range="zero_one",
        base_channels=8,
        seed=42,
    )

    attention_feature_layers = [
        module for module in attention.features
        if not isinstance(module, SelfAttention2d)
    ]
    assert len(list(baseline.features)) == len(attention_feature_layers)
    for base_layer, attention_layer in zip(
        baseline.features, attention_feature_layers
    ):
        base_state = base_layer.state_dict()
        attention_state = attention_layer.state_dict()
        assert base_state.keys() == attention_state.keys()
        for key in base_state:
            assert torch.equal(base_state[key], attention_state[key])


def test_save_sample_grid_creates_comparable_real_and_generated_image(tmp_path: Path) -> None:
    real = torch.rand(2, 3, 32, 32)
    generated = torch.rand(2, 3, 32, 32)
    output = tmp_path / "samples" / "comparison.png"

    save_sample_grid(
        real,
        generated,
        ["A dog running through grass", "A red car parked by a house"],
        output,
        image_range="zero_one",
    )

    assert output.is_file()
    with Image.open(output) as image:
        assert image.mode == "RGB"
        assert image.size[0] > 64
        assert image.size[1] > 64


def test_save_sample_grid_converts_minus_one_to_one_range(tmp_path: Path) -> None:
    real = torch.zeros(1, 3, 16, 16)
    generated = torch.ones(1, 3, 16, 16)
    output = tmp_path / "minus_one_one.png"

    save_sample_grid(
        real,
        generated,
        ["test caption"],
        output,
        image_range="minus_one_one",
    )

    with Image.open(output) as image:
        assert image.mode == "RGB"
        assert image.size[0] > 32


def test_attention_and_baseline_use_matched_latent_rng_seed() -> None:
    from scripts.train_coco_text_cgan import set_seed

    set_seed(1234)
    baseline_noise = torch.randn(2, 16)
    set_seed(1234)
    attention_noise = torch.randn(2, 16)

    assert torch.equal(baseline_noise, attention_noise)


def test_checkpoint_round_trip_restores_models_optimizers_and_sampler(tmp_path: Path) -> None:
    from scripts.train_coco_text_cgan import (
        _atomic_torch_save,
        _checkpoint_payload,
        _load_checkpoint,
        set_seed,
    )
    from src.data.resumable_random_sampler import ResumableRandomSampler
    from src.training.coco_text_cgan_trainer import COCOTextCGANTrainer

    set_seed(4)
    generator, discriminator = build_models(
        "attention",
        latent_dim=16,
        text_embedding_dim=512,
        condition_dim=32,
        image_size=64,
        image_range="zero_one",
        base_channels=8,
        seed=4,
    )
    trainer = COCOTextCGANTrainer(generator, discriminator, device="cpu")
    sampler = ResumableRandomSampler(list(range(19)), seed=4)
    sampler_iterator = iter(sampler)
    next(sampler_iterator)
    next(sampler_iterator)

    images = torch.rand(2, 3, 64, 64)
    text = torch.rand(2, 7, 512)
    mask = torch.ones(2, 7, dtype=torch.long)
    trainer.train_step(
        images, text, mask,
        mismatched_text_embeddings=text.flip(0),
        mismatched_attention_mask=mask.flip(0),
    )

    signature = {
        "base_channels": 8,
        "latent_dim": 16,
        "condition_dim": 32,
        "text_embedding_dim": 512,
        "image_size": 64,
        "num_channels": 3,
        "image_range": "zero_one",
        "text_model_name": "test",
        "max_caption_length": 77,
        "batch_size": 2,
        "mismatched_caption_negatives": True,
        "sample_count": 1,
        "seed": 4,
    }
    payload = _checkpoint_payload(
        architecture="attention",
        global_step=1,
        model_signature=signature,
        trainer=trainer,
        sampler=sampler,
    )
    checkpoint = tmp_path / "checkpoint_latest.pt"
    _atomic_torch_save(payload, checkpoint)

    set_seed(999)
    restored_generator, restored_discriminator = build_models(
        "attention",
        latent_dim=16,
        text_embedding_dim=512,
        condition_dim=32,
        image_size=64,
        image_range="zero_one",
        base_channels=8,
        seed=999,
    )
    restored_trainer = COCOTextCGANTrainer(
        restored_generator, restored_discriminator, device="cpu"
    )
    restored_sampler = ResumableRandomSampler(list(range(19)), seed=4)
    restored_step = _load_checkpoint(
        checkpoint,
        architecture="attention",
        model_signature=signature,
        trainer=restored_trainer,
        sampler=restored_sampler,
        device=torch.device("cpu"),
    )

    assert restored_step == 1
    assert restored_sampler.state_dict() == sampler.state_dict()
    for original, restored in zip(
        trainer.generator.state_dict().values(),
        restored_trainer.generator.state_dict().values(),
    ):
        assert torch.equal(original, restored)
    for original, restored in zip(
        trainer.discriminator.state_dict().values(),
        restored_trainer.discriminator.state_dict().values(),
    ):
        assert torch.equal(original, restored)
    assert restored_trainer.generator_optimizer.state_dict()["state"].keys() == (
        trainer.generator_optimizer.state_dict()["state"].keys()
    )
