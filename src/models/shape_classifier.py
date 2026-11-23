
from __future__ import annotations

import torch
from torch import nn


class ShapeClassifier(nn.Module):
    """CNN classifier for synthetic circle, square and triangle images."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()

        if num_classes <= 0:
            raise ValueError("num_classes must be positive")

        self.features = nn.Sequential(
            # Block 1: 1 x 64 x 64 -> 32 x 32 x 32
            nn.Conv2d(
                1, 32, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 2: 32 x 32 x 32 -> 64 x 16 x 16
            nn.Conv2d(
                32, 64, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 3: 64 x 16 x 16 -> 128 x 8 x 8
            nn.Conv2d(
                64, 128, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError(
                "Expected input shape [N, 1, H, W]"
            )

        if images.shape[1] != 1:
            raise ValueError(
                "Expected single-channel grayscale images"
            )

        features = self.features(images)
        pooled = self.pool(features)

        return self.classifier(pooled)
