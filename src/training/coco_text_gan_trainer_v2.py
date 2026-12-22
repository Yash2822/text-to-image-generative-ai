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
    """Hinge GAN with paired frozen-CLIP guidance and no batch contrastive loss."""

    def __init__(self, generator, discriminator, clip_teacher, *, device="cpu",
                 generator_learning_rate=1e-4, discriminator_learning_rate=2e-4,
                 beta1=0.0, beta2=0.9, clip_pair_weight=1.0,
                 patch_loss_weight=0.5, gradient_clip_norm=5.0):
        if not isinstance(generator, COCOTextGANGeneratorV2):
            raise TypeError("generator must be COCOTextGANGeneratorV2")
        if not isinstance(discriminator, COCOTextGANDiscriminatorV2):
            raise TypeError("discriminator must be COCOTextGANDiscriminatorV2")
        if not callable(getattr(clip_teacher, "encode_images", None)):
            raise TypeError("clip_teacher must expose encode_images")
        if generator.image_size != discriminator.image_size:
            raise ValueError("generator/discriminator image sizes must match")
        if generator.text_embedding_dim != discriminator.text_embedding_dim:
            raise ValueError("generator/discriminator text dimensions must match")
        for name, value in (("generator_learning_rate", generator_learning_rate),
                            ("discriminator_learning_rate", discriminator_learning_rate),
                            ("clip_pair_weight", clip_pair_weight),
                            ("patch_loss_weight", patch_loss_weight),
                            ("gradient_clip_norm", gradient_clip_norm)):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError("Adam beta values must be in [0, 1)")
        self.generator, self.discriminator = generator.to(device), discriminator.to(device)
        self.clip_teacher, self.device = clip_teacher, torch.device(device)
        self.clip_pair_weight, self.patch_loss_weight = clip_pair_weight, patch_loss_weight
        self.gradient_clip_norm = gradient_clip_norm
        self.generator_optimizer = Adam(self.generator.parameters(), lr=generator_learning_rate,
                                        betas=(beta1, beta2))
        self.discriminator_optimizer = Adam(self.discriminator.parameters(), lr=discriminator_learning_rate,
                                            betas=(beta1, beta2))

    def train_step(self, images, text_features, image_ids):
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("images must have shape [batch, channels, height, width]")
        if images.shape[0] < 1:
            raise ValueError("batch size must be at least 1")
        if not isinstance(text_features, torch.Tensor) or text_features.ndim != 2:
            raise ValueError("text_features must have shape [batch, projection_dim]")
        if text_features.shape != (images.shape[0], self.generator.text_embedding_dim):
            raise ValueError("text feature shape does not match image batch/model")
        if not isinstance(image_ids, torch.Tensor) or image_ids.shape != (images.shape[0],):
            raise ValueError("image_ids must have shape [batch]")
        expected = (3, self.generator.image_size, self.generator.image_size)
        if tuple(images.shape[1:]) != expected:
            raise ValueError(f"Expected image shape {expected}, got {tuple(images.shape[1:])}")
        images = images.to(self.device, dtype=torch.float32)
        text_features = F.normalize(text_features.to(self.device, dtype=torch.float32).detach().clone(), dim=-1)
        batch = images.shape[0]
        self.generator.train()
        self.discriminator.train()

        # D learns unconditional realism only. This works with batch size one.
        self.discriminator_optimizer.zero_grad(set_to_none=True)
        old_g_mode = self.generator.training
        self.generator.eval()
        try:
            with torch.no_grad():
                fake = self.generator(torch.randn(batch, self.generator.latent_dim, device=self.device), text_features)
        finally:
            self.generator.train(old_g_mode)
        real_global, real_patch = self.discriminator.encode_image(images)
        fake_global, fake_patch = self.discriminator.encode_image(fake)
        real_logits = self.discriminator.unconditional_logits(real_global)
        fake_logits = self.discriminator.unconditional_logits(fake_global)
        d_global = F.relu(1 - real_logits).mean() + F.relu(1 + fake_logits).mean()
        d_patch = F.relu(1 - real_patch).mean() + F.relu(1 + fake_patch).mean()
        d_loss = d_global + self.patch_loss_weight * d_patch
        d_loss.backward()
        clip_grad_norm_(self.discriminator.parameters(), self.gradient_clip_norm)
        self.discriminator_optimizer.step()

        # G receives adversarial gradients and one per-example CLIP alignment loss.
        self.generator_optimizer.zero_grad(set_to_none=True)
        old_d_mode = self.discriminator.training
        states = [p.requires_grad for p in self.discriminator.parameters()]
        self.discriminator.eval()
        for p in self.discriminator.parameters():
            p.requires_grad_(False)
        try:
            generated = self.generator(torch.randn(batch, self.generator.latent_dim, device=self.device), text_features)
            global_features, patch_logits = self.discriminator.encode_image(generated)
            g_adv = -self.discriminator.unconditional_logits(global_features).mean()
            g_adv = g_adv - self.patch_loss_weight * patch_logits.mean()
            clip_image = F.normalize(self.clip_teacher.encode_images(generated, track_input_grad=True).float(), dim=-1)
            cosine = (clip_image * text_features).sum(dim=-1)
            g_clip = (1 - cosine).mean()
            g_loss = g_adv + self.clip_pair_weight * g_clip
            g_loss.backward()
            clip_grad_norm_(self.generator.parameters(), self.gradient_clip_norm)
            self.generator_optimizer.step()
        finally:
            for p, state in zip(self.discriminator.parameters(), states):
                p.requires_grad_(state)
            self.discriminator.train(old_d_mode)

        metrics = {
            "generator_loss": float(g_loss.detach()),
            "discriminator_loss": float(d_loss.detach()),
            "generator_adversarial_loss": float(g_adv.detach()),
            "generator_clip_pair_loss": float(g_clip.detach()),
            "discriminator_global_hinge_loss": float(d_global.detach()),
            "discriminator_patch_hinge_loss": float(d_patch.detach()),
            "clip_pair_cosine_similarity": float(cosine.detach().mean()),
            "discriminator_real_score": float(real_logits.detach().mean()),
            "discriminator_fake_score": float(fake_logits.detach().mean()),
        }
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(f"Non-finite training metric: {metrics}")
        return metrics
