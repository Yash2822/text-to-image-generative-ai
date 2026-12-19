from __future__ import annotations

import pytest
import torch
from src.models.coco_text_cgan_attention import (
    COCOAttentionTextCGANDiscriminator,
    COCOAttentionTextCGANGenerator,
)
from src.models.self_attention import SelfAttention2d
from src.training.coco_text_cgan_trainer import COCOTextCGANTrainer


def test_self_attention_is_identity_at_initialization() -> None:
    attention = SelfAttention2d(channels=16)
    features = torch.randn(2, 16, 8, 8)

    output = attention(features)

    assert torch.equal(output, features)
    assert attention.gamma.item() == 0.0


def test_self_attention_preserves_shape_and_is_finite() -> None:
    attention = SelfAttention2d(channels=32)
    features = torch.randn(1, 32, 32, 32)
    with torch.no_grad():
        output = attention(features)

    assert output.shape == features.shape
    assert torch.isfinite(output).all()


def test_self_attention_gamma_receives_gradient() -> None:
    attention = SelfAttention2d(channels=16)
    features = torch.randn(2, 16, 8, 8, requires_grad=True)

    attention(features).square().mean().backward()

    assert attention.gamma.grad is not None
    assert torch.isfinite(attention.gamma.grad)
    assert attention.gamma.grad.abs().item() > 0.0
    assert features.grad is not None


def test_self_attention_rejects_invalid_input_shape() -> None:
    attention = SelfAttention2d(channels=8)
    with pytest.raises(ValueError, match="batch, channels, height, width"):
        attention(torch.randn(2, 8, 16))


def test_self_attention_rejects_channel_mismatch() -> None:
    attention = SelfAttention2d(channels=8)
    with pytest.raises(ValueError, match="Expected 8 feature channels"):
        attention(torch.randn(2, 4, 8, 8))


def test_self_attention_rejects_invalid_channel_count() -> None:
    with pytest.raises(ValueError, match="positive"):
        SelfAttention2d(channels=0)


def test_self_attention_rejects_spatial_dimensions_below_two() -> None:
    attention = SelfAttention2d(channels=8)
    with pytest.raises(ValueError, match="at least 2"):
        attention(torch.randn(1, 8, 1, 4))


def test_attention_generator_output_and_attention_placement() -> None:
    generator = COCOAttentionTextCGANGenerator(
        image_size=64,
        base_channels=8,
    )
    captured_shapes: list[tuple[int, ...]] = []
    hook = generator.self_attention.register_forward_hook(
        lambda _module, _inputs, output: captured_shapes.append(tuple(output.shape))
    )
    try:
        output = generator(
            torch.randn(1, generator.latent_dim),
            torch.randn(1, 9, generator.text_embedding_dim),
            torch.ones(1, 9, dtype=torch.long),
        )
    finally:
        hook.remove()

    assert output.shape == (1, 3, 64, 64)
    assert torch.isfinite(output).all()
    assert captured_shapes == [(1, 8, 32, 32)]


def test_attention_discriminator_contains_one_attention_stage() -> None:
    discriminator = COCOAttentionTextCGANDiscriminator(
        image_size=64,
        base_channels=8,
    )
    modules = [module for module in discriminator.features if isinstance(module, SelfAttention2d)]

    assert len(modules) == 1
    assert discriminator.self_attention.channels == 32

    logits = discriminator(
        torch.rand(1, 3, 64, 64),
        torch.randn(1, 9, 512),
        torch.ones(1, 9, dtype=torch.long),
    )
    assert logits.shape == (1, 1)
    assert torch.isfinite(logits).all()


def test_attention_models_support_256_rgb_images() -> None:
    generator = COCOAttentionTextCGANGenerator(
        image_size=256,
        base_channels=8,
    )
    discriminator = COCOAttentionTextCGANDiscriminator(
        image_size=256,
        base_channels=8,
    )
    text = torch.randn(1, 11, 512)
    mask = torch.ones(1, 11, dtype=torch.long)
    noise = torch.randn(1, generator.latent_dim)

    with torch.no_grad():
        images = generator(noise, text, mask)
        logits = discriminator(images, text, mask)

    assert images.shape == (1, 3, 256, 256)
    assert logits.shape == (1, 1)
    assert torch.isfinite(images).all()
    assert torch.isfinite(logits).all()
    assert generator.self_attention.channels == 16
    assert discriminator.self_attention.channels == 64


def test_attention_models_run_training_step_with_inference_tensors() -> None:
    generator = COCOAttentionTextCGANGenerator(
        image_size=64,
        base_channels=8,
    )
    discriminator = COCOAttentionTextCGANDiscriminator(
        image_size=64,
        base_channels=8,
    )
    trainer = COCOTextCGANTrainer(
        generator,
        discriminator,
        device="cpu",
    )

    with torch.inference_mode():
        text_embeddings = torch.randn(1, 9, 512)
        attention_mask = torch.ones(1, 9, dtype=torch.long)
    images = torch.rand(1, 3, 64, 64)

    metrics = trainer.train_step(images, text_embeddings, attention_mask)

    assert set(metrics) == {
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
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert any(
        parameter.grad is not None
        for parameter in generator.self_attention.parameters()
    )
    assert any(
        parameter.grad is not None
        for parameter in discriminator.self_attention.parameters()
    )
