from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

try:
    from transformers import (
        CLIPTextModelWithProjection,
        CLIPVisionModelWithProjection,
    )
except ImportError:  # Keep model-independent tests/imports available without Transformers.
    CLIPTextModelWithProjection = None  # type: ignore[assignment,misc]
    CLIPVisionModelWithProjection = None  # type: ignore[assignment,misc]


if TYPE_CHECKING:
    from src.text.tokenizer import TokenizedText


@dataclass(frozen=True)
class CLIPAlignmentFeatures:
    """Projected CLIP text representation in the shared image-text space."""

    text_features: torch.Tensor  # [batch, projection_dim], L2-normalized


class CLIPAlignmentEncoder:
    """Frozen CLIP text and vision encoders for semantic GAN conditioning.

    Unlike masked-mean pooling over token hidden states, this uses CLIP's
    pretrained text projection (`text_embeds`) and the matching pretrained
    vision projection (`image_embeds`). Both outputs occupy the same learned
    multimodal space. The vision model remains frozen, but its forward pass can
    retain an input gradient so a generator can be guided by CLIP similarity.
    """

    IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
    IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str | torch.device = "cpu",
        image_size: int = 224,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
            raise ValueError("image_size must be a positive integer")
        if CLIPTextModelWithProjection is None or CLIPVisionModelWithProjection is None:
            raise ImportError(
                "transformers is required to load CLIPAlignmentEncoder. "
                "Install the project's pinned requirements first."
            )

        self.model_name = model_name.strip()
        try:
            self.device = torch.device(device)
        except (TypeError, RuntimeError) as exc:
            raise ValueError(f"Invalid device: {device!r}") from exc
        self.image_size = image_size

        self.text_model = CLIPTextModelWithProjection.from_pretrained(self.model_name)
        self.vision_model = CLIPVisionModelWithProjection.from_pretrained(self.model_name)
        self.text_model.to(self.device).eval()
        self.vision_model.to(self.device).eval()

        for model in (self.text_model, self.vision_model):
            for parameter in model.parameters():
                parameter.requires_grad_(False)

        text_projection_dim = int(self.text_model.config.projection_dim)
        vision_projection_dim = int(self.vision_model.config.projection_dim)
        if text_projection_dim != vision_projection_dim:
            raise RuntimeError(
                "CLIP text and vision projection dimensions differ: "
                f"{text_projection_dim} != {vision_projection_dim}"
            )
        self.projection_dim = text_projection_dim
        self.max_length = int(self.text_model.config.max_position_embeddings)
        self._mean = torch.tensor(
            self.IMAGE_MEAN, device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            self.IMAGE_STD, device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)

    def encode_text(self, tokenized: "TokenizedText") -> torch.Tensor:
        """Return normalized projected text embeddings [B, projection_dim]."""
        if not hasattr(tokenized, "input_ids") or not hasattr(tokenized, "attention_mask"):
            raise TypeError("tokenized must expose input_ids and attention_mask tensors")
        input_ids = tokenized.input_ids
        attention_mask = tokenized.attention_mask
        if not isinstance(input_ids, torch.Tensor) or not isinstance(attention_mask, torch.Tensor):
            raise TypeError("TokenizedText fields must be PyTorch tensors")
        if input_ids.ndim != 2 or attention_mask.ndim != 2:
            raise ValueError("input_ids and attention_mask must be two-dimensional")
        if input_ids.shape != attention_mask.shape:
            raise ValueError("input_ids and attention_mask shapes must match")
        if input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError("tokenized batch and sequence must be non-empty")
        if input_ids.shape[1] > self.max_length:
            raise ValueError(
                f"sequence length {input_ids.shape[1]} exceeds CLIP limit {self.max_length}"
            )
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use an integer tensor dtype")
        if attention_mask.dtype not in (
            torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
        ):
            raise TypeError("attention_mask must use an integer or boolean dtype")
        if torch.any((attention_mask != 0) & (attention_mask != 1)):
            raise ValueError("attention_mask values must be binary")
        if torch.any(attention_mask.sum(dim=1) <= 0):
            raise ValueError("every caption must contain at least one unmasked token")

        with torch.inference_mode():
            outputs = self.text_model(
                input_ids=input_ids.to(self.device, dtype=torch.long),
                attention_mask=attention_mask.to(self.device, dtype=torch.long),
            )
            text_features = getattr(outputs, "text_embeds", None)
            if not isinstance(text_features, torch.Tensor):
                raise RuntimeError("CLIP text model did not return text_embeds")
            if text_features.ndim != 2 or text_features.shape != (
                input_ids.shape[0], self.projection_dim
            ):
                raise RuntimeError(
                    "Unexpected CLIP text embedding shape: "
                    f"{tuple(text_features.shape)}"
                )
            if not torch.isfinite(text_features).all():
                raise FloatingPointError("CLIP text embeddings contain non-finite values")
            return F.normalize(text_features.float(), p=2, dim=-1)

    def preprocess_images(self, images: torch.Tensor) -> torch.Tensor:
        """Resize RGB [0,1] images and apply the official CLIP channel normalization."""
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("images must have shape [batch, 3, height, width]")
        if images.shape[0] == 0 or images.shape[1] != 3:
            raise ValueError("images must be a non-empty RGB batch")
        if not images.is_floating_point():
            raise TypeError("images must use a floating-point dtype")
        if not torch.isfinite(images).all():
            raise ValueError("images contain non-finite values")
        if images.detach().amin().item() < -1e-5 or images.detach().amax().item() > 1.00001:
            raise ValueError("CLIP image input must be in [0, 1]")

        images = images.to(device=self.device, dtype=torch.float32)
        resized = F.interpolate(
            images,
            size=(self.image_size, self.image_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        return (resized - self._mean) / self._std

    def encode_images(
        self,
        images: torch.Tensor,
        *,
        track_input_grad: bool = False,
    ) -> torch.Tensor:
        """Return normalized projected image embeddings.

        For discriminator/evaluation calls, use `track_input_grad=False`.
        For generator CLIP guidance, use `True`: CLIP weights remain frozen,
        while autograd propagates gradients through CLIP back to generated pixels.
        """
        pixel_values = self.preprocess_images(images)
        if track_input_grad:
            # Do not use inference_mode/no_grad here: the generator needs the
            # derivative of the frozen CLIP image encoder with respect to pixels.
            outputs = self.vision_model(pixel_values=pixel_values)
        else:
            with torch.inference_mode():
                outputs = self.vision_model(pixel_values=pixel_values)

        image_features = getattr(outputs, "image_embeds", None)
        if not isinstance(image_features, torch.Tensor):
            raise RuntimeError("CLIP vision model did not return image_embeds")
        if image_features.ndim != 2 or image_features.shape != (
            images.shape[0], self.projection_dim
        ):
            raise RuntimeError(
                f"Unexpected CLIP image embedding shape: {tuple(image_features.shape)}"
            )
        if not torch.isfinite(image_features).all():
            raise FloatingPointError("CLIP image embeddings contain non-finite values")
        return F.normalize(image_features.float(), p=2, dim=-1)
