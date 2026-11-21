
from __future__ import annotations

import torch
from torch import nn


class CGANDiscriminator(nn.Module):
    """Convolutional conditional discriminator returning real/fake logits."""

    def __init__(
        self,
        image_size: int = 64,
        num_channels: int = 1,
        num_classes: int = 3,
        label_embedding_dim: int = 16,
    ) -> None:
        super().__init__()

        if image_size != 64:
            raise ValueError("This discriminator currently supports 64x64 images")
        if num_channels <= 0:
            raise ValueError("num_channels must be positive")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if label_embedding_dim <= 0:
            raise ValueError("label_embedding_dim must be positive")

        self.image_size = image_size
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.label_embedding_dim = label_embedding_dim

        # Project class labels into a spatial conditioning map.
        self.label_embedding = nn.Embedding(
            num_classes,
            label_embedding_dim,
        )

        self.label_projection = nn.Linear(
            label_embedding_dim,
            image_size * image_size,
        )

        input_channels = num_channels + 1

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 4 * 4, 1),
        )

    def forward(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Return one real/fake logit per image."""

        expected_shape = (
            self.num_channels,
            self.image_size,
            self.image_size,
        )

        if images.ndim != 4:
            raise ValueError(
                "images must have shape [batch_size, channels, height, width]"
            )

        if tuple(images.shape[1:]) != expected_shape:
            raise ValueError(
                f"Expected image shape {expected_shape}, "
                f"got {tuple(images.shape[1:])}"
            )

        if labels.ndim != 1:
            raise ValueError("labels must have shape [batch_size]")

        if images.shape[0] != labels.shape[0]:
            raise ValueError(
                "images and labels must have the same batch size"
            )

        if labels.numel() and (
            labels.min().item() < 0
            or labels.max().item() >= self.num_classes
        ):
            raise ValueError("labels contain an invalid class index")

        labels = labels.long()

        label_embeddings = self.label_embedding(labels)

        label_map = self.label_projection(label_embeddings)
        label_map = label_map.view(
            images.shape[0],
            1,
            self.image_size,
            self.image_size,
        )

        conditioned_images = torch.cat(
            [images, label_map],
            dim=1,
        )

        features = self.features(conditioned_images)

        return self.classifier(features)
