from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.coco_text_gan_v2 import (
    COCOTextGANDiscriminatorV2,
    COCOTextGANGeneratorV2,
)
from src.training.coco_text_gan_trainer_v2 import COCOTextGANTrainerV2


class FakeCLIPVisionTeacher:
    def __init__(self):
        self.projection = torch.nn.Linear(3, 512, bias=False)
        for parameter in self.projection.parameters():
            parameter.requires_grad_(False)

    def encode_images(self, images: torch.Tensor, *, track_input_grad: bool = False):
        pooled = images.mean(dim=(2, 3))
        if track_input_grad:
            features = self.projection(pooled)
        else:
            with torch.no_grad():
                features = self.projection(pooled)
        return F.normalize(features, dim=-1)


def _trainer():
    generator = COCOTextGANGeneratorV2(image_size=64, base_channels=8)
    discriminator = COCOTextGANDiscriminatorV2(image_size=64, base_channels=8)
    return generator, discriminator, COCOTextGANTrainerV2(
        generator, discriminator, FakeCLIPVisionTeacher(), device="cpu"
    )


def test_trainer_runs_update_with_small_batch_and_paired_clip_guidance():
    generator, discriminator, trainer = _trainer()
    images = torch.rand(2, 3, 64, 64)
    text = F.normalize(torch.randn(2, 512), dim=-1)
    ids = torch.tensor([1, 2])
    g_before = [parameter.detach().clone() for parameter in generator.parameters() if parameter.requires_grad]
    d_before = [parameter.detach().clone() for parameter in discriminator.parameters() if parameter.requires_grad]
    metrics = trainer.train_step(images, text, ids)
    assert set(metrics) == {
        "generator_loss", "discriminator_loss", "generator_adversarial_loss",
        "generator_clip_pair_loss", "discriminator_global_hinge_loss",
        "discriminator_patch_hinge_loss", "clip_pair_cosine_similarity",
        "discriminator_real_score", "discriminator_fake_score",
    }
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    g_after = [parameter.detach() for parameter in generator.parameters() if parameter.requires_grad]
    d_after = [parameter.detach() for parameter in discriminator.parameters() if parameter.requires_grad]
    assert any(not torch.equal(before, after) for before, after in zip(g_before, g_after))
    assert any(not torch.equal(before, after) for before, after in zip(d_before, d_after))


def test_trainer_supports_batch_size_one_without_contrastive_negatives():
    _, _, trainer = _trainer()
    metrics = trainer.train_step(
        torch.rand(1, 3, 64, 64), F.normalize(torch.randn(1, 512), dim=-1),
        torch.tensor([123])
    )
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())


def test_trainer_rejects_mismatched_image_text_batch():
    _, _, trainer = _trainer()
    try:
        trainer.train_step(torch.rand(2, 3, 64, 64), torch.rand(1, 512), torch.tensor([1, 2]))
    except ValueError as error:
        assert "text feature shape" in str(error)
    else:
        raise AssertionError("expected shape validation")
