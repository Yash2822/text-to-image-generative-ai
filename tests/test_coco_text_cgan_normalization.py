from __future__ import annotations

import torch
from torch import nn

from src.models.coco_text_cgan import (
    COCOTextCGANDiscriminator,
    COCOTextCGANGenerator,
)
from src.models.coco_text_cgan_attention import (
    COCOAttentionTextCGANDiscriminator,
    COCOAttentionTextCGANGenerator,
)


def _assert_groupnorm_only(module: nn.Module) -> None:
    norms = [layer for layer in module.modules() if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
    assert norms == []
    assert any(isinstance(layer, nn.GroupNorm) for layer in module.modules())


def _models(attention: bool = False):
    generator_type = COCOAttentionTextCGANGenerator if attention else COCOTextCGANGenerator
    discriminator_type = COCOAttentionTextCGANDiscriminator if attention else COCOTextCGANDiscriminator
    generator = generator_type(
        latent_dim=12,
        text_embedding_dim=32,
        condition_dim=16,
        image_size=64,
        num_channels=3,
        base_channels=8,
    )
    discriminator = discriminator_type(
        text_embedding_dim=32,
        image_size=64,
        num_channels=3,
        base_channels=8,
    )
    return generator, discriminator


def test_baseline_models_use_groupnorm_without_batchnorm() -> None:
    generator, discriminator = _models(attention=False)
    _assert_groupnorm_only(generator)
    _assert_groupnorm_only(discriminator)


def test_attention_models_use_groupnorm_without_batchnorm() -> None:
    generator, discriminator = _models(attention=True)
    _assert_groupnorm_only(generator)
    _assert_groupnorm_only(discriminator)


def test_baseline_generator_output_is_mode_invariant() -> None:
    generator, _ = _models(attention=False)
    noise = torch.randn(2, 12)
    text = torch.randn(2, 9, 32)
    mask = torch.tensor([[1] * 7 + [0] * 2, [1] * 9])

    generator.train()
    train_output = generator(noise, text, mask)
    generator.eval()
    eval_output = generator(noise, text, mask)

    assert torch.allclose(train_output, eval_output, atol=0.0, rtol=0.0)


def test_baseline_discriminator_output_is_mode_invariant() -> None:
    _, discriminator = _models(attention=False)
    images = torch.rand(2, 3, 64, 64)
    text = torch.randn(2, 9, 32)
    mask = torch.ones(2, 9, dtype=torch.long)

    discriminator.train()
    train_output = discriminator(images, text, mask)
    discriminator.eval()
    eval_output = discriminator(images, text, mask)

    assert torch.allclose(train_output, eval_output, atol=0.0, rtol=0.0)


def test_attention_generator_output_is_mode_invariant() -> None:
    generator, _ = _models(attention=True)
    noise = torch.randn(2, 12)
    text = torch.randn(2, 9, 32)
    mask = torch.ones(2, 9, dtype=torch.long)

    generator.train()
    train_output = generator(noise, text, mask)
    generator.eval()
    eval_output = generator(noise, text, mask)

    assert torch.allclose(train_output, eval_output, atol=0.0, rtol=0.0)


def test_attention_discriminator_output_is_mode_invariant() -> None:
    _, discriminator = _models(attention=True)
    images = torch.rand(2, 3, 64, 64)
    text = torch.randn(2, 9, 32)
    mask = torch.ones(2, 9, dtype=torch.long)

    discriminator.train()
    train_output = discriminator(images, text, mask)
    discriminator.eval()
    eval_output = discriminator(images, text, mask)

    assert torch.allclose(train_output, eval_output, atol=0.0, rtol=0.0)
