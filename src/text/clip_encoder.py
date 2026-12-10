from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import CLIPTextModel

from src.text.tokenizer import TokenizedText


@dataclass(frozen=True)
class TextEmbeddings:
    """Token-level CLIP text representations.

    embeddings has shape [batch_size, sequence_length, hidden_size].
    attention_mask is returned alongside embeddings so downstream components
    can distinguish real tokens from padding positions.

    These are token-level hidden states, not CLIP's projected global
    text-image similarity features.
    """

    embeddings: torch.Tensor
    attention_mask: torch.Tensor | None = None


class CLIPTextEncoder:
    """Encodes tokenized text into frozen CLIP token-level representations."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str | torch.device = "cpu",
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")

        self.model_name = model_name.strip()
        try:
            self.device = torch.device(device)
        except (TypeError, RuntimeError) as exc:
            raise ValueError(f"Invalid device: {device!r}") from exc

        self.model = CLIPTextModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @property
    def hidden_size(self) -> int:
        """Return the encoder hidden dimension."""
        return int(self.model.config.hidden_size)

    @property
    def max_length(self) -> int:
        """Return the maximum supported sequence length."""
        return int(self.model.config.max_position_embeddings)

    def encode(self, tokenized: TokenizedText) -> TextEmbeddings:
        """Encode tokenized text and preserve its attention mask."""
        if not isinstance(tokenized, TokenizedText):
            raise TypeError("tokenized must be a TokenizedText instance")

        input_ids = tokenized.input_ids
        attention_mask = tokenized.attention_mask

        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a PyTorch tensor")
        if not isinstance(attention_mask, torch.Tensor):
            raise TypeError("attention_mask must be a PyTorch tensor")

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must be a two-dimensional tensor "
                "with shape [batch, sequence]"
        )

        if attention_mask.ndim != 2:
            raise ValueError(
                "attention_mask must be a two-dimensional tensor "
                "with shape [batch, sequence]"
        )
        if input_ids.shape != attention_mask.shape:
            raise ValueError(
                "input_ids and attention_mask must have identical shapes"
            )
        if input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError("Tokenized input batch and sequence must be non-empty")
        if input_ids.shape[1] > self.max_length:
            raise ValueError(
                f"Sequence length {input_ids.shape[1]} exceeds encoder limit "
                f"{self.max_length}"
            )
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use an integer tensor dtype")
        if attention_mask.dtype not in (
            torch.bool,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise TypeError("attention_mask must use an integer or boolean dtype")

        input_ids = input_ids.to(device=self.device, dtype=torch.long)
        attention_mask = attention_mask.to(
            device=self.device, dtype=torch.long
        )

        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        token_embeddings = outputs.last_hidden_state
        expected_shape = (
            input_ids.shape[0],
            input_ids.shape[1],
            self.hidden_size,
        )
        if tuple(token_embeddings.shape) != expected_shape:
            raise RuntimeError(
                f"CLIP returned shape {tuple(token_embeddings.shape)}, "
                f"expected {expected_shape}"
            )

        return TextEmbeddings(
            embeddings=token_embeddings,
            attention_mask=attention_mask,
        )
