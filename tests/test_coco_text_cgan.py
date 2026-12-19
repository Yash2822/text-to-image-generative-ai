from __future__ import annotations

import pytest
import torch

from src.models.coco_text_cgan import (
    COCOTextCGANDiscriminator,
    COCOTextCGANGenerator,
    masked_mean_pool_text,
)
from src.training.coco_text_cgan_trainer import COCOTextCGANTrainer


def test_masked_mean_pool_ignores_padding() -> None:
    embeddings = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]]
    )
    mask = torch.tensor([[1, 1, 0]])

    pooled = masked_mean_pool_text(embeddings, mask)

    assert torch.allclose(pooled, torch.tensor([[2.0, 3.0]]))


def test_masked_mean_pool_rejects_all_padding_caption() -> None:
    with pytest.raises(ValueError, match="at least one"):
        masked_mean_pool_text(torch.randn(2, 5, 4), torch.zeros(2, 5, dtype=torch.long))


def test_masked_mean_pool_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="dimensions must match"):
        masked_mean_pool_text(torch.randn(2, 5, 4), torch.ones(2, 4))


def test_masked_mean_pool_rejects_non_binary_mask() -> None:
    with pytest.raises(ValueError, match="binary"):
        masked_mean_pool_text(
            torch.randn(1, 3, 4),
            torch.tensor([[1, 0, 2]], dtype=torch.long),
        )


def test_text_generator_output_shape_and_range() -> None:
    generator = COCOTextCGANGenerator(
        image_size=64,
        base_channels=8,
    )
    noise = torch.randn(2, generator.latent_dim)
    text = torch.randn(2, 12, generator.text_embedding_dim)
    mask = torch.ones(2, 12, dtype=torch.long)

    images = generator(noise, text, mask)

    assert images.shape == (2, 3, 64, 64)
    assert torch.isfinite(images).all()
    assert images.min() >= 0.0
    assert images.max() <= 1.0


def test_text_generator_supports_minus_one_to_one_range() -> None:
    generator = COCOTextCGANGenerator(
        image_size=64,
        base_channels=8,
        image_range="minus_one_one",
    )
    images = generator(
        torch.randn(1, 100),
        torch.randn(1, 8, 512),
        torch.ones(1, 8, dtype=torch.long),
    )
    assert images.min() >= -1.0
    assert images.max() <= 1.0


def test_text_generator_receives_gradients() -> None:
    generator = COCOTextCGANGenerator(image_size=64, base_channels=8)
    images = generator(
        torch.randn(2, 100),
        torch.randn(2, 10, 512),
        torch.ones(2, 10, dtype=torch.long),
    )
    images.mean().backward()

    assert any(
        parameter.grad is not None
        and torch.count_nonzero(parameter.grad).item() > 0
        for parameter in generator.parameters()
    )


def test_text_generator_rejects_invalid_noise_dimension() -> None:
    generator = COCOTextCGANGenerator(image_size=64, base_channels=8)
    with pytest.raises(ValueError, match="latent dimension"):
        generator(
            torch.randn(2, 50),
            torch.randn(2, 8, 512),
            torch.ones(2, 8, dtype=torch.long),
        )


def test_text_discriminator_returns_logits_and_receives_gradients() -> None:
    discriminator = COCOTextCGANDiscriminator(
        image_size=64,
        base_channels=8,
    )
    images = torch.rand(2, 3, 64, 64)
    text = torch.randn(2, 10, 512)
    mask = torch.ones(2, 10, dtype=torch.long)

    logits = discriminator(images, text, mask)
    assert logits.shape == (2, 1)
    assert torch.isfinite(logits).all()

    logits.mean().backward()
    assert any(
        parameter.grad is not None
        and torch.count_nonzero(parameter.grad).item() > 0
        for parameter in discriminator.parameters()
    )


def test_text_models_support_coco_256_rgb_shape() -> None:
    generator = COCOTextCGANGenerator(
        image_size=256,
        base_channels=8,
    )
    discriminator = COCOTextCGANDiscriminator(
        image_size=256,
        base_channels=8,
    )
    noise = torch.randn(1, 100)
    text = torch.randn(1, 9, 512)
    mask = torch.ones(1, 9, dtype=torch.long)

    with torch.no_grad():
        images = generator(noise, text, mask)
        logits = discriminator(images, text, mask)

    assert images.shape == (1, 3, 256, 256)
    assert logits.shape == (1, 1)


def test_text_trainer_runs_update_with_inference_mode_clip_features() -> None:
    generator = COCOTextCGANGenerator(
        image_size=64,
        base_channels=8,
    )
    discriminator = COCOTextCGANDiscriminator(
        image_size=64,
        base_channels=8,
    )
    trainer = COCOTextCGANTrainer(
        generator,
        discriminator,
        device="cpu",
    )

    images = torch.rand(2, 3, 64, 64)
    with torch.inference_mode():
        # Mirrors CLIPTextEncoder.encode(), which returns inference tensors.
        text_embeddings = torch.randn(2, 10, 512)
        attention_mask = torch.ones(2, 10, dtype=torch.long)

    generator_before = next(generator.parameters()).detach().clone()
    discriminator_before = next(discriminator.parameters()).detach().clone()
    metrics = trainer.train_step(images, text_embeddings, attention_mask)

    expected = {
        "generator_loss",
        "discriminator_loss",
        "discriminator_real_loss",
        "discriminator_fake_loss",
        "discriminator_mismatch_loss",
        "discriminator_real_probability",
        "discriminator_fake_probability",
        "discriminator_mismatch_probability",
        "generator_fake_probability",
    }
    assert set(metrics) == expected
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert not torch.equal(generator_before, next(generator.parameters()).detach())
    assert not torch.equal(
        discriminator_before,
        next(discriminator.parameters()).detach(),
    )


def test_models_reject_non_power_of_two_image_sizes() -> None:
    with pytest.raises(ValueError, match="power of two"):
        COCOTextCGANGenerator(image_size=100)
    with pytest.raises(ValueError, match="power of two"):
        COCOTextCGANDiscriminator(image_size=100)


def test_text_trainer_uses_mismatched_real_caption_negatives() -> None:
    generator = COCOTextCGANGenerator(image_size=64, base_channels=8)
    discriminator = COCOTextCGANDiscriminator(image_size=64, base_channels=8)
    trainer = COCOTextCGANTrainer(generator, discriminator, device="cpu")

    images = torch.rand(2, 3, 64, 64)
    text = torch.randn(2, 9, 512)
    mask = torch.ones(2, 9, dtype=torch.long)
    wrong_text = text.flip(0).clone()
    wrong_mask = mask.flip(0).clone()

    metrics = trainer.train_step(
        images,
        text,
        mask,
        mismatched_text_embeddings=wrong_text,
        mismatched_attention_mask=wrong_mask,
    )

    assert metrics["discriminator_mismatch_loss"] > 0.0
    assert 0.0 <= metrics["discriminator_mismatch_probability"] <= 1.0
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())


def test_text_trainer_requires_mismatch_arguments_together() -> None:
    generator = COCOTextCGANGenerator(image_size=64, base_channels=8)
    discriminator = COCOTextCGANDiscriminator(image_size=64, base_channels=8)
    trainer = COCOTextCGANTrainer(generator, discriminator, device="cpu")

    with pytest.raises(ValueError, match="must be provided together"):
        trainer.train_step(
            torch.rand(2, 3, 64, 64),
            torch.randn(2, 9, 512),
            torch.ones(2, 9, dtype=torch.long),
            mismatched_text_embeddings=torch.randn(2, 9, 512),
        )
