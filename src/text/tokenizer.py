from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import CLIPTokenizer

from src.text.preprocessing import TextPreprocessor


@dataclass(frozen=True)
class TokenizedText:
    """Tokenized text batch.

    input_ids and attention_mask both have shape [batch_size, sequence_length].
    Attention-mask value 1 means a real token; 0 means padding.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class CLIPTextTokenizer:
    """Validated wrapper around a pretrained Hugging Face CLIP tokenizer."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        max_length: int | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")

        self.model_name = model_name.strip()
        self.tokenizer = CLIPTokenizer.from_pretrained(self.model_name)

        model_max_length = self.tokenizer.model_max_length
        if (
            isinstance(model_max_length, bool)
            or not isinstance(model_max_length, int)
            or model_max_length <= 0
        ):
            raise ValueError(
                "The loaded tokenizer does not expose a valid model_max_length"
            )

        if max_length is None:
            resolved_max_length = model_max_length
        else:
            if isinstance(max_length, bool) or not isinstance(max_length, int):
                raise TypeError("max_length must be an integer")
            if max_length <= 0:
                raise ValueError("max_length must be positive")
            if max_length > model_max_length:
                raise ValueError(
                    f"max_length ({max_length}) cannot exceed the tokenizer "
                    f"limit ({model_max_length})"
                )
            resolved_max_length = max_length

        self.max_length = resolved_max_length

    def tokenize(self, texts: list[str]) -> TokenizedText:
        """Preprocess and tokenize a non-empty batch of strings."""
        if not isinstance(texts, list):
            raise TypeError("texts must be a list")
        if not texts:
            raise ValueError("texts must contain at least one text")

        processed = TextPreprocessor.preprocess_batch(texts)
        encoded = self.tokenizer(
            processed,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("Tokenizer input_ids must be a PyTorch tensor")
        if not isinstance(attention_mask, torch.Tensor):
            raise TypeError("Tokenizer attention_mask must be a PyTorch tensor")
        if input_ids.ndim != 2 or attention_mask.ndim != 2:
            raise ValueError("Tokenizer outputs must be two-dimensional tensors")
        if input_ids.shape != attention_mask.shape:
            raise ValueError(
                "Tokenizer input_ids and attention_mask must have identical shapes"
            )
        if input_ids.shape[0] != len(processed):
            raise ValueError(
                "Tokenizer output batch size does not match the input batch"
            )
        if input_ids.shape[1] != self.max_length:
            raise ValueError(
                "Tokenizer output sequence length does not match max_length"
            )

        return TokenizedText(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
