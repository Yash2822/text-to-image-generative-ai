from __future__ import annotations

import pytest
import torch

from src.models.coco_text_gan_v2 import (
    COCOTextGANDiscriminatorV2,
    COCOTextGANGeneratorV2,
)


@pytest.mark.parametrize("use_attention", [False, True])
def test_generator_output_shape_range_and_gradients(use_attention):
    generator = COCOTextGANGeneratorV2(
        image_size=64, base_channels=8, use_attention=use_attention
    )
    noise = torch.randn(2, 100)
    text = torch.nn.functional.normalize(torch.randn(2, 512), dim=-1)
    images = generator(noise, text)
    assert images.shape == (2, 3, 64, 64)
    assert images.min() >= 0 and images.max() <= 1
    images.mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in generator.parameters())


@pytest.mark.parametrize("use_attention", [False, True])
def test_discriminator_outputs_and_gradients(use_attention):
    discriminator = COCOTextGANDiscriminatorV2(
        image_size=64, base_channels=8, use_attention=use_attention
    )
    images = torch.rand(2, 3, 64, 64)
    text = torch.nn.functional.normalize(torch.randn(2, 512), dim=-1)
    global_features, patch_logits = discriminator.encode_image(images)
    assert global_features.shape == (2, discriminator.feature_dim)
    assert patch_logits.ndim == 4 and patch_logits.shape[:2] == (2, 1)
    logits = discriminator(images, text)
    assert logits.shape == (2, 1)
    assert torch.isfinite(logits).all()
    logits.mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in discriminator.parameters())


def test_models_reject_invalid_text_shape():
    generator = COCOTextGANGeneratorV2(image_size=64, base_channels=8)
    with pytest.raises(ValueError, match="text_features"):
        generator(torch.randn(2, 100), torch.randn(2, 77, 512))


def test_models_support_256_rgb_shape():
    generator = COCOTextGANGeneratorV2(image_size=256, base_channels=8)
    discriminator = COCOTextGANDiscriminatorV2(image_size=256, base_channels=8)
    text = torch.randn(1, 512)
    with torch.no_grad():
        images = generator(torch.randn(1, 100), text)
        logits = discriminator(images, text)
    assert images.shape == (1, 3, 256, 256)
    assert logits.shape == (1, 1)
