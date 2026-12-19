from __future__ import annotations

import math

import torch
from torch import nn


class SelfAttention2d(nn.Module):
    """Spatial self-attention for BCHW feature maps.

    Queries are computed at full spatial resolution. Keys and values are
    computed after 2x average pooling, reducing the attention matrix size by
    four times without changing the output resolution. The residual scale is
    initialized to zero, so the module initially behaves as an identity map.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int):
            raise TypeError("channels must be an integer")
        if channels <= 0:
            raise ValueError("channels must be positive")

        self.channels = channels
        self.query_channels = max(1, channels // 8)
        self.value_channels = max(1, channels // 2)

        self.query = nn.Conv2d(
            channels, self.query_channels, kernel_size=1, bias=False
        )
        self.key = nn.Conv2d(
            channels, self.query_channels, kernel_size=1, bias=False
        )
        self.value = nn.Conv2d(
            channels, self.value_channels, kernel_size=1, bias=False
        )
        self.output_projection = nn.Conv2d(
            self.value_channels, channels, kernel_size=1, bias=False
        )
        self.spatial_reduction = nn.AvgPool2d(kernel_size=2, stride=2)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not isinstance(features, torch.Tensor) or features.ndim != 4:
            raise ValueError(
                "features must have shape [batch, channels, height, width]"
            )
        if features.shape[1] != self.channels:
            raise ValueError(
                f"Expected {self.channels} feature channels, "
                f"got {features.shape[1]}"
            )
        if features.shape[0] == 0 or features.shape[2] == 0 or features.shape[3] == 0:
            raise ValueError("feature batch and spatial dimensions must be non-empty")
        if features.shape[2] < 2 or features.shape[3] < 2:
            raise ValueError("feature height and width must both be at least 2")

        reduced = self.spatial_reduction(features)

        # [B, H*W, Cq] x [B, Cq, Hk*Wk] -> [B, H*W, Hk*Wk]
        query = self.query(features).flatten(start_dim=2).transpose(1, 2)
        key = self.key(reduced).flatten(start_dim=2)
        value = self.value(reduced).flatten(start_dim=2).transpose(1, 2)

        attention_logits = torch.bmm(query, key)
        attention_logits = attention_logits * (self.query_channels ** -0.5)
        attention_weights = torch.softmax(attention_logits, dim=-1)

        attended = torch.bmm(attention_weights, value)
        attended = attended.transpose(1, 2).reshape(
            features.shape[0],
            self.value_channels,
            features.shape[2],
            features.shape[3],
        )
        attended = self.output_projection(attended)
        return features + self.gamma * attended
