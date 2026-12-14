from __future__ import annotations

import math

import torch
from torch import nn


def _group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """Create normalization without batch-dependent running statistics.

    GroupNorm behaves identically in train() and eval() mode, making it a
    better fit than BatchNorm for the batch-size-one GAN pilot.
    """
    if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
        raise ValueError("channels must be a positive integer")
    groups = min(max_groups, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(num_groups=groups, num_channels=channels)


def masked_mean_pool_text(
    text_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Pool token-level text features while excluding padding positions.

    Args:
        text_embeddings: Float tensor shaped [batch, sequence, text_dim].
        attention_mask: Binary tensor shaped [batch, sequence], where 1 marks
            a real token and 0 marks padding.

    Returns:
        A tensor shaped [batch, text_dim].
    """
    if not isinstance(text_embeddings, torch.Tensor):
        raise TypeError("text_embeddings must be a torch.Tensor")
    if not isinstance(attention_mask, torch.Tensor):
        raise TypeError("attention_mask must be a torch.Tensor")
    if text_embeddings.ndim != 3:
        raise ValueError(
            "text_embeddings must have shape [batch, sequence, text_dim]"
        )
    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [batch, sequence]")
    if text_embeddings.shape[:2] != attention_mask.shape:
        raise ValueError(
            "text_embeddings and attention_mask batch/sequence dimensions "
            "must match"
        )
    if text_embeddings.shape[0] == 0 or text_embeddings.shape[1] == 0:
        raise ValueError("text batch and sequence length must be non-empty")
    if not text_embeddings.is_floating_point():
        raise TypeError("text_embeddings must have a floating-point dtype")

    if attention_mask.dtype not in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TypeError("attention_mask must use an integer or boolean dtype")

    mask = attention_mask.to(
        device=text_embeddings.device,
        dtype=text_embeddings.dtype,
    )
    if torch.any((mask != 0) & (mask != 1)):
        raise ValueError("attention_mask values must be binary (0 or 1)")
    token_counts = mask.sum(dim=1, keepdim=True)
    if torch.any(token_counts <= 0):
        raise ValueError("Every caption must contain at least one unmasked token")

    weighted_embeddings = text_embeddings * mask.unsqueeze(-1)
    return weighted_embeddings.sum(dim=1) / token_counts


def _validate_text_batch(
    text_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    batch_size: int,
    embedding_dim: int,
) -> None:
    if not isinstance(text_embeddings, torch.Tensor):
        raise TypeError("text_embeddings must be a torch.Tensor")
    if text_embeddings.ndim != 3:
        raise ValueError(
            "text_embeddings must have shape [batch, sequence, text_dim]"
        )
    if text_embeddings.shape[0] != batch_size:
        raise ValueError("image/noise and text batch sizes must match")
    if text_embeddings.shape[-1] != embedding_dim:
        raise ValueError(f"text embedding dimension must be {embedding_dim}")
    if not isinstance(attention_mask, torch.Tensor):
        raise TypeError("attention_mask must be a torch.Tensor")
    if attention_mask.ndim != 2 or attention_mask.shape != text_embeddings.shape[:2]:
        raise ValueError(
            "attention_mask must match text batch/sequence dimensions"
        )


class _TextConditionedUpsampleBlock(nn.Module):
    """Upsample feature maps and modulate them with a text condition."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        condition_dim: int,
    ) -> None:
        super().__init__()
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            _group_norm(out_channels),
        )
        self.condition = nn.Linear(condition_dim, out_channels * 2)
        self.activation = nn.ReLU(inplace=True)

    def forward(
        self,
        features: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        features = self.upsample(features)
        gamma, beta = self.condition(condition).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return self.activation(features * (1.0 + gamma) + beta)


def _validate_image_size(image_size: int) -> int:
    if isinstance(image_size, bool) or not isinstance(image_size, int):
        raise TypeError("image_size must be an integer")
    if image_size < 64 or image_size & (image_size - 1):
        raise ValueError("image_size must be a power of two and at least 64")
    return int(math.log2(image_size // 4))


class COCOTextCGANGenerator(nn.Module):
    """Text-conditioned RGB generator for COCO-sized images.

    CLIP token features are masked-mean-pooled into one caption vector. That
    vector modulates each upsampling stage through feature-wise affine
    conditioning. GroupNorm avoids batch-dependent running-statistics
    differences in the batch-size-one training setup. The model is
    intentionally separate from the legacy
    64x64 grayscale, class-label CGAN so its checkpoints and tests remain
    backward compatible.
    """

    def __init__(
        self,
        latent_dim: int = 100,
        text_embedding_dim: int = 512,
        condition_dim: int = 256,
        image_size: int = 256,
        num_channels: int = 3,
        base_channels: int = 16,
        image_range: str = "zero_one",
    ) -> None:
        super().__init__()
        _validate_image_size(image_size)
        for name, value in (
            ("latent_dim", latent_dim),
            ("text_embedding_dim", text_embedding_dim),
            ("condition_dim", condition_dim),
            ("num_channels", num_channels),
            ("base_channels", base_channels),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if image_range not in ("zero_one", "minus_one_one"):
            raise ValueError(
                "image_range must be 'zero_one' or 'minus_one_one'"
            )

        self.latent_dim = latent_dim
        self.noise_dim = latent_dim
        self.text_embedding_dim = text_embedding_dim
        self.condition_dim = condition_dim
        self.image_size = image_size
        self.num_channels = num_channels
        self.base_channels = base_channels
        self.image_range = image_range

        self.text_projection = nn.Sequential(
            nn.LayerNorm(text_embedding_dim),
            nn.Linear(text_embedding_dim, condition_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        num_upsamples = _validate_image_size(image_size)
        initial_channels = base_channels * (2 ** min(num_upsamples - 2, 4))
        self.initial_channels = initial_channels
        self.project = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, initial_channels * 4 * 4),
            nn.LayerNorm(initial_channels * 4 * 4),
            nn.ReLU(inplace=True),
        )

        blocks: list[nn.Module] = []
        in_channels = initial_channels
        minimum_channels = max(base_channels // 2, 8)
        for index in range(num_upsamples - 1):
            out_channels = max(
                minimum_channels,
                initial_channels // (2 ** (index + 1)),
            )
            blocks.append(
                _TextConditionedUpsampleBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    condition_dim=condition_dim,
                )
            )
            in_channels = out_channels

        self.upsample_blocks = nn.ModuleList(blocks)
        self.output_layer = nn.ConvTranspose2d(
            in_channels,
            num_channels,
            kernel_size=4,
            stride=2,
            padding=1,
        )
        self.output_activation: nn.Module = (
            nn.Sigmoid() if image_range == "zero_one" else nn.Tanh()
        )

    def forward(
        self,
        noise: torch.Tensor,
        text_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(noise, torch.Tensor) or noise.ndim != 2:
            raise ValueError("noise must have shape [batch, latent_dim]")
        if noise.shape[1] != self.latent_dim:
            raise ValueError(
                f"noise latent dimension must be {self.latent_dim}"
            )
        _validate_text_batch(
            text_embeddings,
            attention_mask,
            batch_size=noise.shape[0],
            embedding_dim=self.text_embedding_dim,
        )

        pooled_text = masked_mean_pool_text(text_embeddings, attention_mask)
        condition = self.text_projection(pooled_text)
        generator_input = torch.cat([noise, condition], dim=1)
        features = self.project(generator_input)
        features = features.view(
            noise.shape[0], self.initial_channels, 4, 4
        )

        for block in self.upsample_blocks:
            features = block(features, condition)

        images = self.output_layer(features)
        return self.output_activation(images)


class COCOTextCGANDiscriminator(nn.Module):
    """Projection discriminator conditioned on CLIP caption features.

    The image pathway produces a global visual feature. A projected caption
    feature contributes a compatibility score, following the projection
    discriminator formulation rather than adding a large full-resolution
    text map to the image.
    """

    def __init__(
        self,
        text_embedding_dim: int = 512,
        image_size: int = 256,
        num_channels: int = 3,
        base_channels: int = 16,
    ) -> None:
        super().__init__()
        num_downsamples = _validate_image_size(image_size)
        for name, value in (
            ("text_embedding_dim", text_embedding_dim),
            ("num_channels", num_channels),
            ("base_channels", base_channels),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        self.text_embedding_dim = text_embedding_dim
        self.image_size = image_size
        self.num_channels = num_channels
        self.base_channels = base_channels

        layers: list[nn.Module] = []
        in_channels = num_channels
        feature_channels = base_channels
        for index in range(num_downsamples):
            out_channels = min(base_channels * (2 ** index), base_channels * 16)
            layers.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=(index == 0),
                )
            )
            if index > 0:
                layers.append(_group_norm(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_channels = out_channels
            feature_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.unconditional_head = nn.Linear(feature_channels, 1)
        self.text_projection = nn.Sequential(
            nn.LayerNorm(text_embedding_dim),
            nn.Linear(text_embedding_dim, feature_channels),
        )
        self.feature_dim = feature_channels

    def forward(
        self,
        images: torch.Tensor,
        text_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        expected_shape = (
            self.num_channels,
            self.image_size,
            self.image_size,
        )
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError(
                "images must have shape [batch, channels, height, width]"
            )
        if tuple(images.shape[1:]) != expected_shape:
            raise ValueError(
                f"Expected image shape {expected_shape}, "
                f"got {tuple(images.shape[1:])}"
            )
        _validate_text_batch(
            text_embeddings,
            attention_mask,
            batch_size=images.shape[0],
            embedding_dim=self.text_embedding_dim,
        )

        pooled_text = masked_mean_pool_text(text_embeddings, attention_mask)
        visual_features = self.pool(self.features(images)).flatten(1)
        projected_text = self.text_projection(pooled_text)

        unconditional_logits = self.unconditional_head(visual_features)
        compatibility_logits = (
            visual_features * projected_text
        ).sum(dim=1, keepdim=True) / math.sqrt(self.feature_dim)
        return unconditional_logits + compatibility_logits
