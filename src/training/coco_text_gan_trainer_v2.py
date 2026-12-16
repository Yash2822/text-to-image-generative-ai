from __future__ import annotations

import math
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam

from src.models.coco_text_gan_v2 import (
    COCOTextGANDiscriminatorV2,
    COCOTextGANGeneratorV2,
)


class CLIPVisionTeacher(Protocol):
    def encode_images(
        self, images: torch.Tensor, *, track_input_grad: bool = False
    ) -> torch.Tensor: ...


def multi_positive_contrastive_loss(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    image_ids: torch.Tensor,
    *,
    logit_scale: torch.Tensor | float = 1.0 / 0.07,
) -> torch.Tensor:
    """Symmetric image-text InfoNCE that treats captions of the same image as positives.

    COCO supplies multiple captions per image. All items sharing an image_id
    are positives, not false-negative off-diagonal pairs.
    """
    if image_embeddings.ndim != 2 or text_embeddings.ndim != 2:
        raise ValueError("image_embeddings and text_embeddings must be rank-2")
    if image_embeddings.shape != text_embeddings.shape:
        raise ValueError("image_embeddings and text_embeddings must have equal shape")
    if image_ids.ndim != 1 or image_ids.shape[0] != image_embeddings.shape[0]:
        raise ValueError("image_ids must have shape [batch]")
    if image_embeddings.shape[0] == 0:
        raise ValueError("contrastive batch must not be empty")
    if not image_embeddings.is_floating_point() or not text_embeddings.is_floating_point():
        raise TypeError("contrastive embeddings must be floating point")
    if not torch.isfinite(image_embeddings).all() or not torch.isfinite(text_embeddings).all():
        raise ValueError("contrastive embeddings must be finite")

    batch_size = image_embeddings.shape[0]
    image_ids = image_ids.to(device=image_embeddings.device, dtype=torch.long)
    if isinstance(logit_scale, torch.Tensor):
        scale = logit_scale.to(device=image_embeddings.device, dtype=image_embeddings.dtype)
    else:
        if logit_scale <= 0:
            raise ValueError("logit_scale must be positive")
        scale = image_embeddings.new_tensor(float(logit_scale))

    image_embeddings = F.normalize(image_embeddings.float(), dim=-1)
    text_embeddings = F.normalize(text_embeddings.float(), dim=-1)
    logits = scale.float() * image_embeddings @ text_embeddings.transpose(0, 1)
    positive_mask = image_ids[:, None].eq(image_ids[None, :])

    # If a batch contains only one unique image, it contains no negatives and
    # cannot provide a contrastive gradient. Return a graph-connected zero.
    if torch.all(positive_mask):
        return logits.sum() * 0.0

    negative_infinity = torch.finfo(logits.dtype).min
    positive_logits = logits.masked_fill(~positive_mask, negative_infinity)
    image_to_text = torch.logsumexp(logits, dim=1) - torch.logsumexp(positive_logits, dim=1)
    text_to_image = torch.logsumexp(logits.transpose(0, 1), dim=1) - torch.logsumexp(
        positive_logits.transpose(0, 1), dim=1
    )
    return 0.5 * (image_to_text.mean() + text_to_image.mean())


def contrastive_retrieval_accuracy(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    image_ids: torch.Tensor,
    *,
    logit_scale: torch.Tensor | float = 1.0 / 0.07,
) -> torch.Tensor:
    """Fraction of image->text and text->image top-1 retrievals with matching image IDs."""
    if image_embeddings.ndim != 2 or image_embeddings.shape != text_embeddings.shape:
        raise ValueError("image/text embeddings must have equal rank-2 shapes")
    if image_ids.ndim != 1 or image_ids.shape[0] != image_embeddings.shape[0]:
        raise ValueError("image_ids must have shape [batch]")
    if isinstance(logit_scale, torch.Tensor):
        scale = logit_scale.to(device=image_embeddings.device, dtype=image_embeddings.dtype)
    else:
        scale = image_embeddings.new_tensor(float(logit_scale))
    image_embeddings = F.normalize(image_embeddings.float(), dim=-1)
    text_embeddings = F.normalize(text_embeddings.float(), dim=-1)
    logits = scale.float() * image_embeddings @ text_embeddings.transpose(0, 1)
    ids = image_ids.to(device=logits.device, dtype=torch.long)
    positive = ids[:, None].eq(ids[None, :])
    image_match = positive.gather(1, logits.argmax(dim=1, keepdim=True)).float().mean()
    text_match = positive.transpose(0, 1).gather(
        1, logits.transpose(0, 1).argmax(dim=1, keepdim=True)
    ).float().mean()
    return 0.5 * (image_match + text_match)


class COCOTextGANTrainerV2:
    """Hinge GAN trainer with learned matching and frozen CLIP semantic guidance."""

    def __init__(
        self,
        generator: COCOTextGANGeneratorV2,
        discriminator: COCOTextGANDiscriminatorV2,
        clip_teacher: CLIPVisionTeacher,
        *,
        device: str | torch.device = "cpu",
        generator_learning_rate: float = 0.0001,
        discriminator_learning_rate: float = 0.0002,
        beta1: float = 0.0,
        beta2: float = 0.9,
        discriminator_alignment_weight: float = 1.0,
        generator_alignment_weight: float = 0.5,
        clip_pair_weight: float = 2.0,
        clip_contrastive_weight: float = 0.5,
        gradient_clip_norm: float = 5.0,
    ) -> None:
        if not isinstance(generator, COCOTextGANGeneratorV2):
            raise TypeError("generator must be COCOTextGANGeneratorV2")
        if not isinstance(discriminator, COCOTextGANDiscriminatorV2):
            raise TypeError("discriminator must be COCOTextGANDiscriminatorV2")
        if not callable(getattr(clip_teacher, "encode_images", None)):
            raise TypeError("clip_teacher must expose encode_images")
        if generator.image_size != discriminator.image_size:
            raise ValueError("generator/discriminator image sizes must match")
        if generator.num_channels != discriminator.num_channels:
            raise ValueError("generator/discriminator channel counts must match")
        if generator.text_embedding_dim != discriminator.text_embedding_dim:
            raise ValueError("generator/discriminator text dimensions must match")
        for name, value in (
            ("generator_learning_rate", generator_learning_rate),
            ("discriminator_learning_rate", discriminator_learning_rate),
            ("gradient_clip_norm", gradient_clip_norm),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        for name, value in (
            ("discriminator_alignment_weight", discriminator_alignment_weight),
            ("generator_alignment_weight", generator_alignment_weight),
            ("clip_pair_weight", clip_pair_weight),
            ("clip_contrastive_weight", clip_contrastive_weight),
        ):
            if value < 0:
                raise ValueError(f"{name} cannot be negative")
        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError("Adam beta values must be in [0, 1)")

        self.generator = generator
        self.discriminator = discriminator
        self.clip_teacher = clip_teacher
        self.device = torch.device(device)
        self.generator.to(self.device)
        self.discriminator.to(self.device)
        self.discriminator_alignment_weight = discriminator_alignment_weight
        self.generator_alignment_weight = generator_alignment_weight
        self.clip_pair_weight = clip_pair_weight
        self.clip_contrastive_weight = clip_contrastive_weight
        self.gradient_clip_norm = gradient_clip_norm

        self.generator_optimizer = Adam(
            self.generator.parameters(),
            lr=generator_learning_rate,
            betas=(beta1, beta2),
        )
        self.discriminator_optimizer = Adam(
            self.discriminator.parameters(),
            lr=discriminator_learning_rate,
            betas=(beta1, beta2),
        )

    def train_step(
        self,
        images: torch.Tensor,
        text_features: torch.Tensor,
        image_ids: torch.Tensor,
    ) -> dict[str, float]:
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("images must have shape [batch, channels, height, width]")
        if images.shape[0] < 2:
            raise ValueError("batch size must be at least 2 for contrastive negatives")
        if not isinstance(text_features, torch.Tensor) or text_features.ndim != 2:
            raise ValueError("text_features must have shape [batch, projection_dim]")
        if text_features.shape[0] != images.shape[0]:
            raise ValueError("image and text batch sizes must match")
        if not isinstance(image_ids, torch.Tensor) or image_ids.ndim != 1:
            raise ValueError("image_ids must have shape [batch]")
        if image_ids.shape[0] != images.shape[0]:
            raise ValueError("image_ids batch size must match images")

        expected_shape = (
            self.generator.num_channels,
            self.generator.image_size,
            self.generator.image_size,
        )
        if tuple(images.shape[1:]) != expected_shape:
            raise ValueError(f"Expected image shape {expected_shape}, got {tuple(images.shape[1:])}")
        if text_features.shape[1] != self.generator.text_embedding_dim:
            raise ValueError(
                f"text feature dimension must be {self.generator.text_embedding_dim}"
            )

        images = images.to(device=self.device, dtype=torch.float32)
        # CLIP text features are produced under inference_mode. Clone them
        # outside inference_mode to make them safe inputs to trainable layers.
        text_features = (
            text_features.to(device=self.device, dtype=torch.float32)
            .detach()
            .clone()
        )
        text_features = F.normalize(text_features, p=2, dim=-1)
        image_ids = image_ids.to(device=self.device, dtype=torch.long)
        batch_size = images.shape[0]

        self.generator.train()
        self.discriminator.train()

        # -------------------------- Discriminator update --------------------------
        self.discriminator_optimizer.zero_grad(set_to_none=True)
        previous_generator_mode = self.generator.training
        self.generator.eval()
        try:
            with torch.no_grad():
                noise = torch.randn(batch_size, self.generator.latent_dim, device=self.device)
                fake_images = self.generator(noise, text_features)
        finally:
            self.generator.train(previous_generator_mode)

        real_global, real_patch = self.discriminator.encode_image(images)
        fake_global, fake_patch = self.discriminator.encode_image(fake_images.detach())
        real_global_logits = self.discriminator.unconditional_logits(real_global)
        fake_global_logits = self.discriminator.unconditional_logits(fake_global)

        d_global_hinge = F.relu(1.0 - real_global_logits).mean() + F.relu(
            1.0 + fake_global_logits
        ).mean()
        d_patch_hinge = F.relu(1.0 - real_patch).mean() + F.relu(1.0 + fake_patch).mean()

        real_image_projection = self.discriminator.project_image(real_global)
        real_text_projection = self.discriminator.project_text(text_features)
        d_alignment_logits = self.discriminator.similarity_logits(
            real_image_projection, real_text_projection
        )
        d_alignment_loss = multi_positive_contrastive_loss(
            real_image_projection,
            real_text_projection,
            image_ids,
            logit_scale=self.discriminator.logit_scale.clamp(max=math.log(100.0)).exp(),
        )
        discriminator_loss = (
            d_global_hinge
            + 0.5 * d_patch_hinge
            + self.discriminator_alignment_weight * d_alignment_loss
        )
        discriminator_loss.backward()
        clip_grad_norm_(self.discriminator.parameters(), self.gradient_clip_norm)
        self.discriminator_optimizer.step()

        d_retrieval_accuracy = contrastive_retrieval_accuracy(
            real_image_projection.detach(),
            real_text_projection.detach(),
            image_ids,
            logit_scale=self.discriminator.logit_scale.detach().clamp(max=math.log(100.0)).exp(),
        )
        positive_mask = image_ids[:, None].eq(image_ids[None, :])
        positive_scores = d_alignment_logits.detach()[positive_mask]
        negative_scores = d_alignment_logits.detach()[~positive_mask]
        positive_similarity = positive_scores.mean() if positive_scores.numel() else images.new_zeros(())
        hard_negative_similarity = (
            negative_scores.max() if negative_scores.numel() else images.new_zeros(())
        )

        # ----------------------------- Generator update ---------------------------
        self.generator_optimizer.zero_grad(set_to_none=True)
        previous_discriminator_mode = self.discriminator.training
        parameter_states = [p.requires_grad for p in self.discriminator.parameters()]
        self.discriminator.eval()
        for parameter in self.discriminator.parameters():
            parameter.requires_grad_(False)
        try:
            noise = torch.randn(batch_size, self.generator.latent_dim, device=self.device)
            generated_images = self.generator(noise, text_features)
            generated_global, generated_patch = self.discriminator.encode_image(generated_images)
            generated_global_logits = self.discriminator.unconditional_logits(generated_global)
            g_adversarial = -generated_global_logits.mean() - 0.5 * generated_patch.mean()

            generated_d_projection = self.discriminator.project_image(generated_global)
            frozen_d_text_projection = self.discriminator.project_text(text_features)
            g_discriminator_alignment = multi_positive_contrastive_loss(
                generated_d_projection,
                frozen_d_text_projection,
                image_ids,
                logit_scale=self.discriminator.logit_scale.clamp(max=math.log(100.0)).exp(),
            )

            clip_image_features = self.clip_teacher.encode_images(
                generated_images, track_input_grad=True
            )
            clip_image_features = F.normalize(clip_image_features.float(), p=2, dim=-1)
            clip_similarity = (clip_image_features * text_features).sum(dim=-1)
            clip_pair_loss = (1.0 - clip_similarity).mean()
            clip_contrastive_loss = multi_positive_contrastive_loss(
                clip_image_features,
                text_features,
                image_ids,
                logit_scale=1.0 / 0.07,
            )

            generator_loss = (
                g_adversarial
                + self.generator_alignment_weight * g_discriminator_alignment
                + self.clip_pair_weight * clip_pair_loss
                + self.clip_contrastive_weight * clip_contrastive_loss
            )
            generator_loss.backward()
            clip_grad_norm_(self.generator.parameters(), self.gradient_clip_norm)
            self.generator_optimizer.step()
        finally:
            for parameter, requires_grad in zip(self.discriminator.parameters(), parameter_states):
                parameter.requires_grad_(requires_grad)
            self.discriminator.train(previous_discriminator_mode)

        with torch.no_grad():
            g_clip_accuracy = contrastive_retrieval_accuracy(
                clip_image_features.detach(),
                text_features,
                image_ids,
                logit_scale=1.0 / 0.07,
            )

        metrics = {
            "generator_loss": float(generator_loss.detach().item()),
            "discriminator_loss": float(discriminator_loss.detach().item()),
            "generator_adversarial_loss": float(g_adversarial.detach().item()),
            "generator_discriminator_alignment_loss": float(
                g_discriminator_alignment.detach().item()
            ),
            "generator_clip_pair_loss": float(clip_pair_loss.detach().item()),
            "generator_clip_contrastive_loss": float(clip_contrastive_loss.detach().item()),
            "discriminator_global_hinge_loss": float(d_global_hinge.detach().item()),
            "discriminator_patch_hinge_loss": float(d_patch_hinge.detach().item()),
            "discriminator_alignment_loss": float(d_alignment_loss.detach().item()),
            "discriminator_match_retrieval_accuracy": float(d_retrieval_accuracy.detach().item()),
            "clip_match_retrieval_accuracy": float(g_clip_accuracy.detach().item()),
            "clip_pair_cosine_similarity": float(clip_similarity.detach().mean().item()),
            "discriminator_real_score": float(real_global_logits.detach().mean().item()),
            "discriminator_fake_score": float(fake_global_logits.detach().mean().item()),
            "discriminator_positive_similarity": float(positive_similarity.item()),
            "discriminator_hard_negative_similarity": float(hard_negative_similarity.item()),
        }
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"Non-finite training metric: {metrics}")
        return metrics
