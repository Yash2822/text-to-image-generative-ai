from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _resolve_device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch environment")
    return device


def _validate_encoded_batch(batch, encoded, hidden_size: int) -> None:
    import torch

    tokenized = batch["tokenized_text"]
    embeddings = encoded.embeddings
    expected_batch, expected_length = tokenized.input_ids.shape
    expected_shape = (expected_batch, expected_length, hidden_size)

    if not isinstance(embeddings, torch.Tensor):
        raise TypeError("CLIP encoder embeddings must be a torch.Tensor")
    if tuple(embeddings.shape) != expected_shape:
        raise ValueError(
            f"Unexpected CLIP embedding shape: {tuple(embeddings.shape)}; "
            f"expected {expected_shape}"
        )
    if not torch.is_floating_point(embeddings):
        raise TypeError("CLIP embeddings must use a floating-point dtype")
    if not torch.isfinite(embeddings).all().item():
        raise ValueError("CLIP embeddings contain NaN or infinity")
    if embeddings.requires_grad:
        raise ValueError("Frozen CLIP smoke test expected embeddings without gradients")

    mask = tokenized.attention_mask
    if mask.shape != tokenized.input_ids.shape:
        raise ValueError("Attention mask shape does not match input IDs")
    if not torch.all((mask == 0) | (mask == 1)).item():
        raise ValueError("Attention mask must contain only 0 and 1")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smoke-test real COCO batches through the frozen CLIP text encoder."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/coco_caption.yaml"),
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "both"),
        default="both",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    args = parser.parse_args()

    import torch

    from src.data.coco_dataloader import build_coco_dataloader
    from src.text.clip_encoder import CLIPTextEncoder
    from src.text.tokenizer import CLIPTextTokenizer
    from src.utils.config import load_config

    config = load_config(args.config)
    coco = config.coco
    device = _resolve_device(args.device)

    if coco.max_caption_length <= 0:
        raise ValueError("max_caption_length must be positive")

    print("=== COCO + CLIP INTEGRATION SMOKE TEST ===")
    print("Device:", device)
    print("Text model:", coco.text_model_name)
    print("Configured token length:", coco.max_caption_length)

    tokenizer = CLIPTextTokenizer(
        model_name=coco.text_model_name,
        max_length=coco.max_caption_length,
    )
    encoder = CLIPTextEncoder(
        model_name=coco.text_model_name,
        device=device,
    )

    if tokenizer.max_length != encoder.max_length:
        raise ValueError(
            "Tokenizer max_length and CLIP encoder positional limit differ: "
            f"{tokenizer.max_length} vs {encoder.max_length}"
        )

    if encoder.model.training:
        raise RuntimeError("CLIP text encoder must be in evaluation mode")
    if any(parameter.requires_grad for parameter in encoder.model.parameters()):
        raise RuntimeError("CLIP text encoder parameters must be frozen")

    splits = ("train", "validation") if args.split == "both" else (args.split,)
    for split in splits:
        print(f"\n--- {split.upper()} ---")
        dataloader = build_coco_dataloader(
            config=config,
            split=split,
            tokenizer=tokenizer,
            seed=config.training.seed,
        )
        batch = next(iter(dataloader))

        with torch.inference_mode():
            encoded = encoder.encode(batch["tokenized_text"])

        _validate_encoded_batch(batch, encoded, encoder.hidden_size)

        print("Image-caption pairs:", len(dataloader.dataset))
        print("Image batch:", tuple(batch["images"].shape), batch["images"].dtype)
        print("Token IDs:", tuple(batch["tokenized_text"].input_ids.shape))
        print("Attention mask:", tuple(batch["tokenized_text"].attention_mask.shape))
        print("Non-padding tokens/sample:", batch["tokenized_text"].attention_mask.sum(1).tolist())
        print("CLIP embeddings:", tuple(encoded.embeddings.shape))
        print("Embedding dtype/device:", encoded.embeddings.dtype, encoded.embeddings.device)
        print(
            "Embedding finite/min/max:",
            bool(torch.isfinite(encoded.embeddings).all().item()),
            float(encoded.embeddings.min().item()),
            float(encoded.embeddings.max().item()),
        )
        print("Embedding requires_grad:", encoded.embeddings.requires_grad)
        print("Sample captions:")
        for index, caption in enumerate(batch["captions"], start=1):
            print(f"  {index}. {caption}")

        del encoded, batch, dataloader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\nCOCO + CLIP integration smoke test: PASS")


if __name__ == "__main__":
    main()
