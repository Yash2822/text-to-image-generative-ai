
from __future__ import annotations

import torch
from torch import nn
from torch.optim import Adam

from src.models.cgan_discriminator import CGANDiscriminator
from src.models.cgan_generator import CGANGenerator


class CGANTrainer:
    """Conditional GAN trainer with separate optimizer learning rates."""

    def __init__(
        self,
        generator: CGANGenerator,
        discriminator: CGANDiscriminator,
        device: str = "cpu",
        noise_dim: int = 100,
        learning_rate: float | None = None,
        generator_learning_rate: float = 0.0002,
        discriminator_learning_rate: float = 0.0001,
        beta1: float = 0.5,
        beta2: float = 0.999,
    ) -> None:
        if noise_dim <= 0:
            raise ValueError("noise_dim must be positive")

        # Backward compatibility:
        # learning_rate, when explicitly provided, overrides both rates.
        if learning_rate is not None:
            if learning_rate <= 0:
                raise ValueError("learning_rate must be positive")
            generator_learning_rate = learning_rate
            discriminator_learning_rate = learning_rate

        if generator_learning_rate <= 0:
            raise ValueError(
                "generator_learning_rate must be positive"
            )

        if discriminator_learning_rate <= 0:
            raise ValueError(
                "discriminator_learning_rate must be positive"
            )

        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("Adam beta values must be in [0, 1)")

        self.generator = generator
        self.discriminator = discriminator
        self.device = torch.device(device)
        self.noise_dim = noise_dim

        self.generator_learning_rate = generator_learning_rate
        self.discriminator_learning_rate = discriminator_learning_rate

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
        labels: torch.Tensor,
    ) -> dict[str, float]:
        """Perform one discriminator update and one generator update."""

        self.generator.train()
        self.discriminator.train()

        images = images.to(self.device)
        labels = labels.to(self.device).long()

        batch_size = images.shape[0]

        if batch_size == 0:
            raise ValueError("training batch must not be empty")

        if labels.ndim != 1 or labels.shape[0] != batch_size:
            raise ValueError(
                "labels must have shape [batch_size]"
            )

        real_targets = torch.ones(
            batch_size, 1, device=self.device
        )

        fake_targets = torch.zeros(
            batch_size, 1, device=self.device
        )

        # --------------------------------------------------
        # 1. Discriminator update
        # --------------------------------------------------

        self.discriminator_optimizer.zero_grad(set_to_none=True)

        real_logits = self.discriminator(images, labels)
        real_loss = self.criterion(real_logits, real_targets)

        noise = torch.randn(
            batch_size,
            self.noise_dim,
            device=self.device,
        )

        # Avoid calculating generator gradients during D update.
        with torch.no_grad():
            fake_images = self.generator(noise, labels)

        fake_logits = self.discriminator(fake_images, labels)
        fake_loss = self.criterion(fake_logits, fake_targets)

        discriminator_loss = real_loss + fake_loss

        discriminator_loss.backward()
        self.discriminator_optimizer.step()

        # Diagnostics from the discriminator's training pass.
        d_real_probability = torch.sigmoid(
            real_logits.detach()
        ).mean()

        d_fake_probability = torch.sigmoid(
            fake_logits.detach()
        ).mean()

        # --------------------------------------------------
        # 2. Generator update
        # --------------------------------------------------

        self.generator_optimizer.zero_grad(set_to_none=True)

        # Freeze discriminator parameters, but preserve gradients
        # through its operations to the generated images.
        for parameter in self.discriminator.parameters():
            parameter.requires_grad_(False)

        try:
            noise = torch.randn(
                batch_size,
                self.noise_dim,
                device=self.device,
            )

            generated_images = self.generator(noise, labels)
            generated_logits = self.discriminator(
                generated_images,
                labels,
            )

            generator_loss = self.criterion(
                generated_logits,
                real_targets,
            )

            generator_loss.backward()
            self.generator_optimizer.step()

        finally:
            for parameter in self.discriminator.parameters():
                parameter.requires_grad_(True)

        g_fake_probability = torch.sigmoid(
            generated_logits.detach()
        ).mean()

        return {
            "generator_loss": float(generator_loss.detach().item()),
            "discriminator_loss": float(discriminator_loss.detach().item()),
            "discriminator_real_loss": float(real_loss.detach().item()),
            "discriminator_fake_loss": float(fake_loss.detach().item()),
            "discriminator_real_probability": float(
                d_real_probability.item()
            ),
            "discriminator_fake_probability": float(
                d_fake_probability.item()
            ),
            "generator_fake_probability": float(
                g_fake_probability.item()
            ),
        }
