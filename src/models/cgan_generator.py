
from __future__ import annotations

import torch
from torch import nn


class ConditionalBlock(nn.Module):
    """Upsampling block with class-conditioned feature modulation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()

        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(out_channels),
        )

        self.condition = nn.Linear(
            embedding_dim,
            out_channels * 2,
        )

        self.activation = nn.ReLU(inplace=True)

    def forward(
        self,
        x: torch.Tensor,
        embedding: torch.Tensor,
    ) -> torch.Tensor:

        x = self.upsample(x)

        gamma, beta = self.condition(embedding).chunk(2, dim=1)

        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)

        x = x * (1.0 + gamma) + beta

        return self.activation(x)


class CGANGenerator(nn.Module):
    """Class-conditioned generator for 64x64 grayscale images."""

    def __init__(
        self,
        latent_dim: int = 100,
        num_classes: int = 3,
        embedding_dim: int = 32,
    ) -> None:
        super().__init__()

        self.latent_dim = latent_dim
        self.noise_dim = latent_dim
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        self.label_embedding = nn.Embedding(
            num_classes,
            embedding_dim,
        )

        self.project = nn.Sequential(
            nn.Linear(
                latent_dim + embedding_dim,
                256 * 4 * 4,
            ),
            nn.LayerNorm(256 * 4 * 4),
            nn.ReLU(inplace=True),
        )

        self.block1 = ConditionalBlock(
            256, 128, embedding_dim
        )

        self.block2 = ConditionalBlock(
            128, 64, embedding_dim
        )

        self.block3 = ConditionalBlock(
            64, 32, embedding_dim
        )

        self.output_layer = nn.Sequential(
            nn.ConvTranspose2d(
                32,
                1,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.Sigmoid(),
        )

    def forward(
        self,
        noise: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:

        if noise.ndim != 2 or noise.shape[1] != self.latent_dim:
            raise ValueError(
                f"noise must have shape [batch_size, {self.latent_dim}]"
            )

        if labels.ndim != 1 or labels.shape[0] != noise.shape[0]:
            raise ValueError(
                "labels must have shape [batch_size]"
            )

        if labels.numel() and (
            labels.min().item() < 0
            or labels.max().item() >= self.num_classes
        ):
            raise ValueError("labels contain an invalid class index")

        embedding = self.label_embedding(labels.long())

        x = torch.cat([noise, embedding], dim=1)

        x = self.project(x)

        x = x.view(
            noise.shape[0],
            256,
            4,
            4,
        )

        x = self.block1(x, embedding)
        x = self.block2(x, embedding)
        x = self.block3(x, embedding)

        return self.output_layer(x)
