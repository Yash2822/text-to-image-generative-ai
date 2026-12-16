from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import spectral_norm

from src.models.self_attention import SelfAttention2d


def _group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    groups = min(max_groups, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def _num_stages(image_size: int) -> int:
    if isinstance(image_size, bool) or not isinstance(image_size, int):
        raise TypeError("image_size must be an integer")
    if image_size < 64 or image_size & (image_size - 1):
        raise ValueError("image_size must be a power of two and at least 64")
    return int(math.log2(image_size // 4))


def _validate_text_features(text_features: torch.Tensor, batch_size: int, text_dim: int) -> None:
    if not isinstance(text_features, torch.Tensor) or text_features.ndim != 2:
        raise ValueError("text_features must have shape [batch, projection_dim]")
    if text_features.shape != (batch_size, text_dim):
        raise ValueError(
            f"text_features must have shape {(batch_size, text_dim)}, "
            f"got {tuple(text_features.shape)}"
        )
    if not text_features.is_floating_point():
        raise TypeError("text_features must use a floating-point dtype")
    if not torch.isfinite(text_features).all():
        raise ValueError("text_features contain non-finite values")


class _ConditionedResidualUpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, condition_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = _group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = _group_norm(out_channels)
        self.film = nn.Linear(condition_dim, out_channels * 2)
        self.skip = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        residual = self.skip(x)

        hidden = self.norm1(self.conv1(x))
        gamma, beta = self.film(condition).chunk(2, dim=1)
        hidden = hidden * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        hidden = F.relu(hidden, inplace=True)
        hidden = self.norm2(self.conv2(hidden))
        return F.relu(hidden + residual, inplace=True)


class COCOTextGANGeneratorV2(nn.Module):
    """Residual 256x256 RGB generator guided by projected CLIP text features."""

    def __init__(
        self,
        *,
        latent_dim: int = 100,
        text_embedding_dim: int = 512,
        condition_dim: int = 256,
        image_size: int = 256,
        num_channels: int = 3,
        base_channels: int = 16,
        use_attention: bool = False,
    ) -> None:
        super().__init__()
        stages = _num_stages(image_size)
        for name, value in (
            ("latent_dim", latent_dim),
            ("text_embedding_dim", text_embedding_dim),
            ("condition_dim", condition_dim),
            ("num_channels", num_channels),
            ("base_channels", base_channels),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if num_channels != 3:
            raise ValueError("COCOTextGANGeneratorV2 requires three RGB channels")

        self.latent_dim = latent_dim
        self.noise_dim = latent_dim
        self.text_embedding_dim = text_embedding_dim
        self.condition_dim = condition_dim
        self.image_size = image_size
        self.num_channels = num_channels
        self.base_channels = base_channels
        self.use_attention = bool(use_attention)

        self.text_conditioner = nn.Sequential(
            nn.LayerNorm(text_embedding_dim),
            nn.Linear(text_embedding_dim, condition_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        initial_channels = min(base_channels * 16, 512)
        self.initial_channels = initial_channels
        self.project = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, initial_channels * 4 * 4),
            nn.LayerNorm(initial_channels * 4 * 4),
            nn.ReLU(inplace=True),
        )

        channels = [initial_channels]
        current = initial_channels
        for _ in range(stages):
            current = max(base_channels, current // 2)
            channels.append(current)
        self.up_blocks = nn.ModuleList(
            [
                _ConditionedResidualUpBlock(
                    channels[index], channels[index + 1], condition_dim
                )
                for index in range(stages)
            ]
        )
        self.output_layer = nn.Conv2d(channels[-1], num_channels, 3, padding=1)

        # Construct attention after shared layers so baseline and attention
        # variants retain identical initial values for all shared parameters.
        self.attention_stage_index = min(2, stages - 1)
        self.self_attention = (
            SelfAttention2d(channels[self.attention_stage_index + 1])
            if self.use_attention
            else nn.Identity()
        )

    def forward(self, noise: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        if not isinstance(noise, torch.Tensor) or noise.ndim != 2:
            raise ValueError("noise must have shape [batch, latent_dim]")
        if noise.shape[1] != self.latent_dim:
            raise ValueError(f"noise latent dimension must be {self.latent_dim}")
        _validate_text_features(text_features, noise.shape[0], self.text_embedding_dim)

        condition = self.text_conditioner(text_features)
        hidden = self.project(torch.cat((noise, condition), dim=1))
        hidden = hidden.view(noise.shape[0], self.initial_channels, 4, 4)
        for index, block in enumerate(self.up_blocks):
            hidden = block(hidden, condition)
            if self.use_attention and index == self.attention_stage_index:
                hidden = self.self_attention(hidden)
        return torch.sigmoid(self.output_layer(hidden))


class _SpectralResidualDownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = spectral_norm(
            nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)
        )
        self.norm1 = _group_norm(out_channels)
        self.conv2 = spectral_norm(nn.Conv2d(out_channels, out_channels, 3, padding=1))
        self.norm2 = _group_norm(out_channels)
        self.skip = spectral_norm(
            nn.Conv2d(in_channels, out_channels, 1, stride=2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.leaky_relu(self.norm1(self.conv1(x)), 0.2, inplace=True)
        hidden = self.norm2(self.conv2(hidden))
        return F.leaky_relu(hidden + self.skip(x), 0.2, inplace=True)


class COCOTextGANDiscriminatorV2(nn.Module):
    """Multi-scale projection discriminator with spectral normalization.

    The global head learns unconditional realism. A separate projection head
    learns image-text alignment with a batch-wise multi-positive contrastive
    objective. The patch head constrains local image structure.
    """

    def __init__(
        self,
        *,
        text_embedding_dim: int = 512,
        image_size: int = 256,
        num_channels: int = 3,
        base_channels: int = 16,
        use_attention: bool = False,
    ) -> None:
        super().__init__()
        stages = _num_stages(image_size)
        for name, value in (
            ("text_embedding_dim", text_embedding_dim),
            ("num_channels", num_channels),
            ("base_channels", base_channels),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if num_channels != 3:
            raise ValueError("COCOTextGANDiscriminatorV2 requires three RGB channels")

        self.text_embedding_dim = text_embedding_dim
        self.image_size = image_size
        self.num_channels = num_channels
        self.base_channels = base_channels
        self.use_attention = bool(use_attention)

        channels = [min(base_channels * (2**index), base_channels * 16) for index in range(stages)]
        blocks: list[nn.Module] = []
        in_channels = num_channels
        for out_channels in channels:
            blocks.append(_SpectralResidualDownBlock(in_channels, out_channels))
            in_channels = out_channels
        self.down_blocks = nn.ModuleList(blocks)
        self.feature_dim = channels[-1]

        self.global_head = spectral_norm(nn.Linear(self.feature_dim, 1))
        self.patch_stage_index = min(2, stages - 1)
        self.patch_head = spectral_norm(
            nn.Conv2d(channels[self.patch_stage_index], 1, kernel_size=1)
        )

        self.image_projection = nn.Linear(self.feature_dim, text_embedding_dim)
        self.text_projection = nn.Sequential(
            nn.LayerNorm(text_embedding_dim),
            nn.Linear(text_embedding_dim, text_embedding_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

        self.attention_stage_index = min(3, stages - 1)
        self.self_attention = (
            SelfAttention2d(channels[self.attention_stage_index])
            if self.use_attention
            else nn.Identity()
        )

    def encode_image(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expected = (self.num_channels, self.image_size, self.image_size)
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("images must have shape [batch, channels, height, width]")
        if tuple(images.shape[1:]) != expected:
            raise ValueError(f"Expected image shape {expected}, got {tuple(images.shape[1:])}")
        if not torch.isfinite(images).all():
            raise ValueError("images contain non-finite values")

        hidden = images
        patch_features: torch.Tensor | None = None
        for index, block in enumerate(self.down_blocks):
            hidden = block(hidden)
            if self.use_attention and index == self.attention_stage_index:
                hidden = self.self_attention(hidden)
            if index == self.patch_stage_index:
                patch_features = hidden
        if patch_features is None:
            raise RuntimeError("patch feature stage was not reached")
        global_features = F.adaptive_avg_pool2d(hidden, 1).flatten(1)
        patch_logits = self.patch_head(patch_features)
        return global_features, patch_logits

    def unconditional_logits(self, global_features: torch.Tensor) -> torch.Tensor:
        return self.global_head(global_features)

    def project_image(self, global_features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.image_projection(global_features), p=2, dim=-1)

    def project_text(self, text_features: torch.Tensor) -> torch.Tensor:
        _validate_text_features(text_features, text_features.shape[0], self.text_embedding_dim)
        return F.normalize(self.text_projection(text_features), p=2, dim=-1)

    def similarity_logits(
        self,
        image_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        scale = self.logit_scale.clamp(max=math.log(100.0)).exp()
        return scale * image_embeddings @ text_embeddings.transpose(0, 1)

    def forward(self, images: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        if images.shape[0] != text_features.shape[0]:
            raise ValueError("image and text batch sizes must match")
        global_features, _ = self.encode_image(images)
        image_embeddings = self.project_image(global_features)
        text_embeddings = self.project_text(text_features)
        diagonal = self.similarity_logits(image_embeddings, text_embeddings).diagonal().unsqueeze(1)
        return self.unconditional_logits(global_features) + diagonal
