from __future__ import annotations

from typing import Any, Protocol

import torch

from src.text.tokenizer import TokenizedText


class TextTokenizer(Protocol):
    def tokenize(self, texts: list[str]) -> TokenizedText: ...


class COCOCaptionCollator:
    """Stack image tensors and tokenize the captions in a batch.

    With the initial Windows configuration (num_workers=0), collation and
    tokenization run in the main process. PyTorch executes collate_fn inside
    worker processes when num_workers > 0, so keep workers at zero until the
    tokenizer and memory behavior have been benchmarked on the target machine.
    """

    def __init__(self, tokenizer: TextTokenizer) -> None:
        if not callable(getattr(tokenizer, "tokenize", None)):
            raise TypeError("tokenizer must expose a callable tokenize method")
        self.tokenizer = tokenizer

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        if not samples:
            raise ValueError("Cannot collate an empty batch")

        images = [sample.get("image") for sample in samples]
        if any(not isinstance(image, torch.Tensor) for image in images):
            raise TypeError("Every sample must contain an image tensor")
        if any(image.ndim != 3 or image.shape[0] != 3 for image in images):
            raise ValueError("Every image tensor must have shape (3, H, W)")

        try:
            image_batch = torch.stack(images, dim=0)
        except RuntimeError as exc:
            raise ValueError(
                "Image tensors in a batch must have identical shapes"
            ) from exc

        captions = [sample.get("caption") for sample in samples]
        if any(not isinstance(caption, str) or not caption.strip() for caption in captions):
            raise ValueError("Every sample must contain a non-empty caption")

        tokenized = self.tokenizer.tokenize(captions)
        if not isinstance(tokenized, TokenizedText):
            raise TypeError("tokenizer.tokenize must return TokenizedText")
        if not isinstance(tokenized.input_ids, torch.Tensor) or not isinstance(
            tokenized.attention_mask, torch.Tensor
        ):
            raise TypeError("TokenizedText fields must both be torch tensors")
        if tokenized.input_ids.ndim != 2 or tokenized.attention_mask.ndim != 2:
            raise ValueError("Tokenized tensors must both be two-dimensional")
        if tokenized.input_ids.shape != tokenized.attention_mask.shape:
            raise ValueError("input_ids and attention_mask shapes must match")
        if tokenized.input_ids.shape[0] != len(samples):
            raise ValueError("Tokenizer output batch size does not match samples")

        return {
            "images": image_batch,
            "tokenized_text": tokenized,
            "captions": captions,
            "image_ids": torch.tensor(
                [sample["image_id"] for sample in samples], dtype=torch.long
            ),
            "caption_ids": torch.tensor(
                [sample["caption_id"] for sample in samples], dtype=torch.long
            ),
            "file_names": [sample["file_name"] for sample in samples],
        }
