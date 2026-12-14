from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import torch

from src.data.coco_dataloader import build_coco_dataloader
from src.models.coco_text_cgan import COCOTextCGANDiscriminator
from src.models.coco_text_cgan_attention import (
    COCOAttentionTextCGANDiscriminator,
    COCOAttentionTextCGANGenerator,
)
from src.text.clip_encoder import CLIPTextEncoder
from src.text.tokenizer import CLIPTextTokenizer
from src.training.coco_text_cgan_trainer import COCOTextCGANTrainer
from src.utils.config import load_config


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run one real COCO + CLIP + self-attention text-CGAN training step."
        )
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/coco_caption.yaml")
    )
    parser.add_argument(
        "--split", choices=("train", "validation"), default="train"
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--base-channels", type=int, default=16)
    args = parser.parse_args()

    if args.batch_size <= 0 or args.base_channels <= 0:
        raise ValueError("batch-size and base-channels must be positive")

    device = resolve_device(args.device)
    config = load_config(args.config)
    coco_config = dataclasses.replace(
        config.coco,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    torch.manual_seed(config.training.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.training.seed)
        torch.cuda.reset_peak_memory_stats(device)

    print("=== COCO + CLIP + SELF-ATTENTION TEXT-CGAN SMOKE TEST ===")
    print(f"Device: {device}")
    print(f"Split: {args.split}")
    print(f"Batch size: {args.batch_size}")
    print(f"Image size: {coco_config.image_size}x{coco_config.image_size}")
    print(f"Image range: {coco_config.image_range}")
    print(f"Base channels: {args.base_channels}")
    print(f"Text model: {coco_config.text_model_name}")

    tokenizer = CLIPTextTokenizer(
        model_name=coco_config.text_model_name,
        max_length=coco_config.max_caption_length,
    )
    encoder = CLIPTextEncoder(
        model_name=coco_config.text_model_name,
        device=device,
    )
    if tokenizer.max_length > encoder.max_length:
        raise ValueError("Tokenizer length exceeds CLIP encoder maximum length")

    dataloader = build_coco_dataloader(
        coco_config,
        args.split,
        tokenizer,
        shuffle=False,
    )
    batch = next(iter(dataloader))
    encoded_text = encoder.encode(batch["tokenized_text"])

    generator = COCOAttentionTextCGANGenerator(
        latent_dim=config.model.latent_dim,
        text_embedding_dim=encoder.hidden_size,
        condition_dim=config.model.embedding_dim,
        image_size=coco_config.image_size,
        num_channels=3,
        base_channels=args.base_channels,
        image_range=coco_config.image_range,
    )
    discriminator = COCOAttentionTextCGANDiscriminator(
        text_embedding_dim=encoder.hidden_size,
        image_size=coco_config.image_size,
        num_channels=3,
        base_channels=args.base_channels,
    )
    trainer = COCOTextCGANTrainer(
        generator=generator,
        discriminator=discriminator,
        device=device,
        noise_dim=config.model.latent_dim,
        generator_learning_rate=config.training.learning_rate,
        discriminator_learning_rate=config.training.learning_rate * 0.5,
        beta1=config.training.beta1,
        beta2=config.training.beta2,
    )

    images = batch["images"]
    print(f"Image batch: {tuple(images.shape)} {images.dtype}")
    print(
        "CLIP token embeddings: "
        f"{tuple(encoded_text.embeddings.shape)} {encoded_text.embeddings.dtype}"
    )
    print(f"Attention mask: {tuple(encoded_text.attention_mask.shape)}")
    print(
        "Generator self-attention: "
        f"after upsampling block {generator.attention_block_index + 1}, "
        f"channels={generator.self_attention.channels}"
    )
    print(
        "Discriminator self-attention: "
        f"after downsampling stage {discriminator.attention_stage_index + 1}, "
        f"channels={discriminator.self_attention.channels}"
    )
    print(f"CLIP output is inference tensor: {encoded_text.embeddings.is_inference()}")
    print("Running one discriminator + generator update...")

    metrics = trainer.train_step(
        images,
        encoded_text.embeddings,
        encoded_text.attention_mask,
    )

    print("\nTraining-step metrics")
    for name, value in metrics.items():
        print(f"  {name}: {value:.6f}")
    if not all(torch.isfinite(torch.tensor(value)) for value in metrics.values()):
        raise RuntimeError("Training step returned non-finite metrics")

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"Peak allocated CUDA memory: {peak_mb:.1f} MiB")

    print("\nCOCO + CLIP + self-attention text-CGAN smoke test: PASS")


if __name__ == "__main__":
    main()
