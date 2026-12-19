from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.coco_text_gan_v2 import (
    COCOTextGANDiscriminatorV2,
    COCOTextGANGeneratorV2,
)
from src.training.coco_text_gan_trainer_v2 import (
    COCOTextGANTrainerV2,
    contrastive_retrieval_accuracy,
    multi_positive_contrastive_loss,
)


class FakeCLIPVisionTeacher:
    def __init__(self) -> None:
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


def test_multi_positive_contrastive_loss_supports_multiple_captions_per_image():
    image = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]]), dim=-1)
    text = image.clone()
    image_ids = torch.tensor([10, 20, 10])
    loss = multi_positive_contrastive_loss(image, text, image_ids, logit_scale=5.0)
    assert torch.isfinite(loss)
    assert loss.item() < 0.5


def test_multi_positive_contrastive_loss_returns_graph_zero_without_negatives():
    image = torch.randn(3, 4, requires_grad=True)
    text = torch.randn(3, 4, requires_grad=True)
    ids = torch.tensor([1, 1, 1])
    loss = multi_positive_contrastive_loss(image, text, ids)
    assert loss.item() == 0.0
    loss.backward()
    assert image.grad is not None and text.grad is not None


def test_contrastive_retrieval_accuracy_is_one_for_matching_vectors():
    image = torch.eye(3)
    text = torch.eye(3)
    ids = torch.tensor([1, 2, 3])
    accuracy = contrastive_retrieval_accuracy(image, text, ids, logit_scale=10.0)
    assert accuracy.item() == 1.0


def test_trainer_runs_full_update_with_clip_guidance():
    generator = COCOTextGANGeneratorV2(image_size=64, base_channels=8)
    discriminator = COCOTextGANDiscriminatorV2(image_size=64, base_channels=8)
    teacher = FakeCLIPVisionTeacher()
    trainer = COCOTextGANTrainerV2(
        generator,
        discriminator,
        teacher,
        device="cpu",
    )

    images = torch.rand(4, 3, 64, 64)
    text_features = F.normalize(torch.randn(4, 512), dim=-1)
    image_ids = torch.tensor([1, 2, 3, 4])
    with torch.inference_mode():
        inference_text_features = text_features.clone()

    g_before = next(generator.parameters()).detach().clone()
    d_before = next(discriminator.parameters()).detach().clone()
    metrics = trainer.train_step(images, inference_text_features, image_ids)

    assert set(metrics) == {
        "generator_loss",
        "discriminator_loss",
        "generator_adversarial_loss",
        "generator_discriminator_alignment_loss",
        "generator_clip_pair_loss",
        "generator_clip_contrastive_loss",
        "discriminator_global_hinge_loss",
        "discriminator_patch_hinge_loss",
        "discriminator_alignment_loss",
        "discriminator_match_retrieval_accuracy",
        "clip_match_retrieval_accuracy",
        "clip_pair_cosine_similarity",
        "discriminator_real_score",
        "discriminator_fake_score",
        "discriminator_positive_similarity",
        "discriminator_hard_negative_similarity",
    }
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert not torch.equal(g_before, next(generator.parameters()).detach())
    assert not torch.equal(d_before, next(discriminator.parameters()).detach())


def test_trainer_requires_two_or_more_samples():
    generator = COCOTextGANGeneratorV2(image_size=64, base_channels=8)
    discriminator = COCOTextGANDiscriminatorV2(image_size=64, base_channels=8)
    trainer = COCOTextGANTrainerV2(generator, discriminator, FakeCLIPVisionTeacher())
    try:
        trainer.train_step(torch.rand(1, 3, 64, 64), torch.rand(1, 512), torch.tensor([1]))
    except ValueError as error:
        assert "at least 2" in str(error)
    else:
        raise AssertionError("expected batch-size validation")
