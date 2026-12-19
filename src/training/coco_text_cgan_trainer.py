from __future__ import annotations

import torch
from torch import nn
from torch.optim import Adam

from src.models.coco_text_cgan import (
    COCOTextCGANDiscriminator,
    COCOTextCGANGenerator,
)


class COCOTextCGANTrainer:
    """One-step adversarial trainer for the CLIP-conditioned COCO GAN."""

    def __init__(
        self,
        generator: COCOTextCGANGenerator,
        discriminator: COCOTextCGANDiscriminator,
        device: str | torch.device = "cpu",
        noise_dim: int | None = None,
        generator_learning_rate: float = 0.0002,
        discriminator_learning_rate: float = 0.0001,
        beta1: float = 0.0,
        beta2: float = 0.9,
    ) -> None:
        if not isinstance(generator, COCOTextCGANGenerator):
            raise TypeError("generator must be a COCOTextCGANGenerator")
        if not isinstance(discriminator, COCOTextCGANDiscriminator):
            raise TypeError("discriminator must be a COCOTextCGANDiscriminator")
        resolved_noise_dim = generator.latent_dim if noise_dim is None else noise_dim
        if (
            isinstance(resolved_noise_dim, bool)
            or not isinstance(resolved_noise_dim, int)
            or resolved_noise_dim <= 0
        ):
            raise ValueError("noise_dim must be a positive integer")
        if resolved_noise_dim != generator.latent_dim:
            raise ValueError("noise_dim must match generator.latent_dim")
        if generator.image_size != discriminator.image_size:
            raise ValueError("generator and discriminator image sizes must match")
        if generator.num_channels != discriminator.num_channels:
            raise ValueError("generator and discriminator channel counts must match")
        if generator.text_embedding_dim != discriminator.text_embedding_dim:
            raise ValueError(
                "generator and discriminator text embedding dimensions must match"
            )
        for name, value in (
            ("generator_learning_rate", generator_learning_rate),
            ("discriminator_learning_rate", discriminator_learning_rate),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("Adam beta values must be in [0, 1)")

        self.generator = generator
        self.discriminator = discriminator
        self.device = torch.device(device)
        self.noise_dim = resolved_noise_dim
        self.generator.to(self.device)
        self.discriminator.to(self.device)

        self.criterion = nn.BCEWithLogitsLoss()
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
        text_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        mismatched_text_embeddings: torch.Tensor | None = None,
        mismatched_attention_mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Update D and G once using a real image-caption batch.

        CLIPTextEncoder currently returns tensors created under inference_mode.
        The detached clone below deliberately materializes ordinary tensors,
        because trainable conditioning projections need to save their inputs
        for backward. Without this clone, autograd raises an inference-tensor
        error during the discriminator/generator backward passes.
        """
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("images must have shape [batch, channels, height, width]")
        if images.shape[0] == 0:
            raise ValueError("training batch must not be empty")
        if not isinstance(text_embeddings, torch.Tensor):
            raise TypeError("text_embeddings must be a torch.Tensor")
        if not isinstance(attention_mask, torch.Tensor):
            raise TypeError("attention_mask must be a torch.Tensor")
        if text_embeddings.shape[0] != images.shape[0]:
            raise ValueError("image and text batch sizes must match")
        if attention_mask.shape != text_embeddings.shape[:2]:
            raise ValueError("attention_mask must match text batch/sequence dimensions")
        if (mismatched_text_embeddings is None) != (mismatched_attention_mask is None):
            raise ValueError(
                "mismatched_text_embeddings and mismatched_attention_mask "
                "must be provided together"
            )
        if mismatched_text_embeddings is not None:
            if not isinstance(mismatched_text_embeddings, torch.Tensor):
                raise TypeError("mismatched_text_embeddings must be a torch.Tensor")
            if not isinstance(mismatched_attention_mask, torch.Tensor):
                raise TypeError("mismatched_attention_mask must be a torch.Tensor")
            if mismatched_text_embeddings.ndim != 3:
                raise ValueError(
                    "mismatched_text_embeddings must have shape "
                    "[batch, sequence, text_dim]"
                )
            if mismatched_text_embeddings.shape[0] != images.shape[0]:
                raise ValueError("mismatched text batch size must match images")
            if mismatched_text_embeddings.shape[-1] != text_embeddings.shape[-1]:
                raise ValueError("mismatched text embedding dimension must match")
            if mismatched_attention_mask.shape != mismatched_text_embeddings.shape[:2]:
                raise ValueError(
                    "mismatched_attention_mask must match mismatched text dimensions"
                )

        expected_image_shape = (
            self.generator.num_channels,
            self.generator.image_size,
            self.generator.image_size,
        )
        if tuple(images.shape[1:]) != expected_image_shape:
            raise ValueError(
                f"Expected image shape {expected_image_shape}, "
                f"got {tuple(images.shape[1:])}"
            )

        images = images.to(device=self.device, dtype=torch.float32)
        # .to() can return the original inference tensor when the device/dtype
        # already match. clone() outside inference_mode creates a normal tensor.
        text_embeddings = (
            text_embeddings.to(device=self.device, dtype=torch.float32)
            .detach()
            .clone()
        )
        attention_mask = attention_mask.to(device=self.device)
        if mismatched_text_embeddings is not None:
            mismatched_text_embeddings = (
                mismatched_text_embeddings.to(
                    device=self.device, dtype=torch.float32
                )
                .detach()
                .clone()
            )
            mismatched_attention_mask = mismatched_attention_mask.to(
                device=self.device
            )
        batch_size = images.shape[0]

        real_targets = torch.ones(batch_size, 1, device=self.device)
        fake_targets = torch.zeros(batch_size, 1, device=self.device)

        self.generator.train()
        self.discriminator.train()

        # 1. Discriminator update. Generate detached fake examples without
        # updating generator parameters. GroupNorm has no running statistics,
        # so the generator's eval mode does not alter normalization behaviour.
        self.discriminator_optimizer.zero_grad(set_to_none=True)
        real_logits = self.discriminator(
            images, text_embeddings, attention_mask
        )
        real_loss = self.criterion(real_logits, real_targets)

        previous_generator_mode = self.generator.training
        self.generator.eval()
        try:
            with torch.no_grad():
                noise = torch.randn(
                    batch_size, self.noise_dim, device=self.device
                )
                fake_images = self.generator(
                    noise, text_embeddings, attention_mask
                )
        finally:
            self.generator.train(previous_generator_mode)

        fake_logits = self.discriminator(
            fake_images.detach(), text_embeddings, attention_mask
        )
        fake_loss = self.criterion(fake_logits, fake_targets)

        if mismatched_text_embeddings is not None:
            # A real image paired with another image's caption is an explicit
            # negative. This prevents the projection discriminator from
            # solving the task using image realism alone while ignoring text.
            mismatched_logits = self.discriminator(
                images,
                mismatched_text_embeddings,
                mismatched_attention_mask,
            )
            mismatched_loss = self.criterion(mismatched_logits, fake_targets)
            discriminator_loss = (
                real_loss + fake_loss + mismatched_loss
            ) / 3.0
            discriminator_mismatch_probability = torch.sigmoid(
                mismatched_logits.detach()
            ).mean()
        else:
            # Kept for low-level model smoke tests. The production experiment
            # script requires batch_size >= 2 and always supplies mismatches.
            mismatched_loss = real_loss.detach().new_zeros(())
            discriminator_loss = (real_loss + fake_loss) / 2.0
            discriminator_mismatch_probability = (
                real_loss.detach().new_zeros(())
            )

        discriminator_loss.backward()
        self.discriminator_optimizer.step()

        discriminator_real_probability = torch.sigmoid(
            real_logits.detach()
        ).mean()
        discriminator_fake_probability = torch.sigmoid(
            fake_logits.detach()
        ).mean()

        # 2. Generator update. Freeze D parameters while preserving gradients
        # to generated pixels. GroupNorm behaves identically in train/eval mode,
        # avoiding the BatchNorm running-statistics mismatch seen in the pilot.
        self.generator_optimizer.zero_grad(set_to_none=True)
        previous_discriminator_mode = self.discriminator.training
        parameter_states = [
            parameter.requires_grad for parameter in self.discriminator.parameters()
        ]
        self.discriminator.eval()
        for parameter in self.discriminator.parameters():
            parameter.requires_grad_(False)
        try:
            noise = torch.randn(
                batch_size, self.noise_dim, device=self.device
            )
            generated_images = self.generator(
                noise, text_embeddings, attention_mask
            )
            generated_logits = self.discriminator(
                generated_images, text_embeddings, attention_mask
            )
            generator_loss = self.criterion(generated_logits, real_targets)
            generator_loss.backward()
            self.generator_optimizer.step()
        finally:
            for parameter, requires_grad in zip(
                self.discriminator.parameters(), parameter_states
            ):
                parameter.requires_grad_(requires_grad)
            self.discriminator.train(previous_discriminator_mode)

        generator_fake_probability = torch.sigmoid(
            generated_logits.detach()
        ).mean()

        return {
            "generator_loss": float(generator_loss.detach().item()),
            "discriminator_loss": float(discriminator_loss.detach().item()),
            "discriminator_real_loss": float(real_loss.detach().item()),
            "discriminator_fake_loss": float(fake_loss.detach().item()),
            "discriminator_mismatch_loss": float(mismatched_loss.detach().item()),
            "discriminator_real_probability": float(
                discriminator_real_probability.item()
            ),
            "discriminator_fake_probability": float(
                discriminator_fake_probability.item()
            ),
            "discriminator_mismatch_probability": float(
                discriminator_mismatch_probability.item()
            ),
            "generator_fake_probability": float(
                generator_fake_probability.item()
            ),
        }
