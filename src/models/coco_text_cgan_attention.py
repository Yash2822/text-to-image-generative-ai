from __future__ import annotations

import math

import torch
from torch import nn

from src.models.coco_text_cgan import (
    COCOTextCGANDiscriminator,
    COCOTextCGANGenerator,
    masked_mean_pool_text,
)
from src.models.self_attention import SelfAttention2d


def _validate_noise_and_text(
    noise: torch.Tensor,
    text_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    latent_dim: int,
    text_embedding_dim: int,
) -> None:
    if not isinstance(noise, torch.Tensor) or noise.ndim != 2:
        raise ValueError("noise must have shape [batch, latent_dim]")
    if noise.shape[1] != latent_dim:
        raise ValueError(f"noise latent dimension must be {latent_dim}")
    if not isinstance(text_embeddings, torch.Tensor) or text_embeddings.ndim != 3:
        raise ValueError(
            "text_embeddings must have shape [batch, sequence, text_dim]"
        )
    if text_embeddings.shape[0] != noise.shape[0]:
        raise ValueError("noise and text batch sizes must match")
    if text_embeddings.shape[-1] != text_embedding_dim:
        raise ValueError(
            f"text embedding dimension must be {text_embedding_dim}"
        )
    if not isinstance(attention_mask, torch.Tensor):
        raise TypeError("attention_mask must be a torch.Tensor")
    if attention_mask.ndim != 2 or attention_mask.shape != text_embeddings.shape[:2]:
        raise ValueError(
            "attention_mask must match text batch/sequence dimensions"
        )


class COCOAttentionTextCGANGenerator(COCOTextCGANGenerator):
    """CLIP-conditioned COCO generator with one spatial self-attention stage.

    The baseline generator is kept intact. This subclass adds attention after
    the third upsampling block, where the 256x256 architecture has 32x32
    feature maps. Smaller supported image sizes place it at the last available
    upsampling block. Attention is residual and starts as an identity mapping.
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
        super().__init__(
            latent_dim=latent_dim,
            text_embedding_dim=text_embedding_dim,
            condition_dim=condition_dim,
            image_size=image_size,
            num_channels=num_channels,
            base_channels=base_channels,
            image_range=image_range,
        )
        if len(self.upsample_blocks) == 0:
            raise ValueError("generator needs at least one upsampling block")

        self.attention_block_index = min(2, len(self.upsample_blocks) - 1)
        attention_channels = self.upsample_blocks[
            self.attention_block_index
        ].upsample[0].out_channels
        self.self_attention = SelfAttention2d(attention_channels)

    def forward(
        self,
        noise: torch.Tensor,
        text_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        _validate_noise_and_text(
            noise,
            text_embeddings,
            attention_mask,
            latent_dim=self.latent_dim,
            text_embedding_dim=self.text_embedding_dim,
        )

        pooled_text = masked_mean_pool_text(text_embeddings, attention_mask)
        condition = self.text_projection(pooled_text)
        generator_input = torch.cat([noise, condition], dim=1)
        features = self.project(generator_input)
        features = features.view(
            noise.shape[0], self.initial_channels, 4, 4
        )

        for index, block in enumerate(self.upsample_blocks):
            features = block(features, condition)
            if index == self.attention_block_index:
                features = self.self_attention(features)

        images = self.output_layer(features)
        return self.output_activation(images)


class COCOAttentionTextCGANDiscriminator(COCOTextCGANDiscriminator):
    """Projection discriminator with spatial self-attention at an intermediate scale.

    The attention layer is inserted after a middle downsampling stage. For
    256x256 inputs this is a 16x16 feature map, keeping the attention matrix
    small enough for constrained GPUs.
    """

    def __init__(
        self,
        text_embedding_dim: int = 512,
        image_size: int = 256,
        num_channels: int = 3,
        base_channels: int = 16,
    ) -> None:
        super().__init__(
            text_embedding_dim=text_embedding_dim,
            image_size=image_size,
            num_channels=num_channels,
            base_channels=base_channels,
        )
        num_downsamples = int(math.log2(self.image_size // 4))
        target_stage = min(3, max(1, num_downsamples - 2))

        rebuilt_layers: list[nn.Module] = []
        completed_stages = 0
        current_channels: int | None = None
        attention_layer_index: int | None = None

        for layer in self.features.children():
            rebuilt_layers.append(layer)
            if isinstance(layer, nn.Conv2d):
                current_channels = layer.out_channels
            elif isinstance(layer, nn.LeakyReLU):
                stage_index = completed_stages
                completed_stages += 1
                if stage_index == target_stage:
                    if current_channels is None:
                        raise RuntimeError(
                            "Could not determine discriminator attention channels"
                        )
                    attention_layer_index = len(rebuilt_layers)
                    rebuilt_layers.append(SelfAttention2d(current_channels))

        if attention_layer_index is None:
            raise RuntimeError(
                "Could not place discriminator self-attention in feature stack"
            )

        self.features = nn.Sequential(*rebuilt_layers)
        self.attention_stage_index = target_stage
        self.attention_layer_index = attention_layer_index

    @property
    def self_attention(self) -> SelfAttention2d:
        """Return the inserted attention module without registering it twice."""
        module = self.features[self.attention_layer_index]
        if not isinstance(module, SelfAttention2d):
            raise RuntimeError("Discriminator attention module is missing")
        return module
