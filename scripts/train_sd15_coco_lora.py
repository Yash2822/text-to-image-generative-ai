from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.training.sd_lora_cache import load_sd_lora_cache, prepare_sd_lora_cache
from src.training.sd_lora_config import load_sd_lora_config, override_config
from src.training.sd_lora_trainer import train_sd_lora


def resolve_device(value: str) -> torch.device:
    normalized = value.strip().lower()
    if normalized == "auto":
        normalized = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(normalized)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("device must be auto, cuda, or cpu")
    return device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Stable Diffusion 1.5 on COCO captions using UNet LoRA."
    )
    parser.add_argument("--config", default="configs/sd15_coco_lora.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr-warmup-steps", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--cache-batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # These modules are part of the host project, not duplicated in this release.
    from src.data.coco_lora_dataset import COCOCaptionImageDataset
    from src.utils.config import load_config
    config = load_sd_lora_config(args.config)
    config = override_config(
        config,
        experiment_name=args.run_name,
        model_revision=args.model_revision,
        output_dir=args.output_dir,
        max_train_steps=args.max_steps,
        lr_warmup_steps=args.lr_warmup_steps,
        max_train_samples=args.max_train_samples,
        resolution=args.resolution,
        rank=args.rank,
        batch_size=args.batch_size,
        cache_batch_size=args.cache_batch_size,
        seed=args.seed,
    )

    device = resolve_device(args.device)
    if device.type == "cpu":
        print("WARNING: CPU LoRA training is supported for debugging but will be very slow.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(f"VRAM: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.2f} GiB")

    output_dir = config.resolved_output_dir()
    checkpoint_path = output_dir / "checkpoint_latest.pt"
    if checkpoint_path.is_file() and not args.resume:
        raise FileExistsError(
            f"Run checkpoint already exists at {checkpoint_path}. Use --resume or choose a new --run-name."
        )
    if args.resume and not checkpoint_path.is_file():
        raise FileNotFoundError(f"No checkpoint to resume: {checkpoint_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = config.resolved_cache_dir()

    project_config = load_config(config.coco_config)
    coco = project_config.coco
    annotation_dir = Path(
        os.path.expandvars(str(coco.annotation_dir))
    ).expanduser().resolve()

    image_dir = Path(
        os.path.expandvars(str(coco.train_image_dir))
    ).expanduser().resolve()

    print("=== COCO DATASET ===")
    print(f"Annotations: {annotation_dir}")
    print(f"Images: {image_dir}")
    print(f"Resolution: {config.resolution}x{config.resolution}")
    print(f"Maximum caption pairs: {config.max_train_samples}")

    dataset = COCOCaptionImageDataset(
        annotation_dir=annotation_dir,
        image_dir=image_dir,
        resolution=config.resolution,
        max_samples=config.max_train_samples,
        seed=config.seed,
    )

    model_tag = config.pretrained_model_id.replace("/", "_")[:40]
    revision_tag = (config.model_revision or "default").replace("/", "_")[:24]
    cache_path = cache_dir / (
        f"{model_tag}_{config.resolution}_{len(dataset)}_{revision_tag}_{dataset.fingerprint[:12]}.pt"
    )

    print(f"Selected image-caption pairs: {len(dataset):,}")
    print(f"Dataset fingerprint: {dataset.fingerprint[:16]}...")
    print(f"Run directory: {output_dir}")
    print(f"Cache file: {cache_path}")

    prepare_sd_lora_cache(
        dataset,
        model_id=config.pretrained_model_id,
        model_revision=config.model_revision,
        resolution=config.resolution,
        cache_path=cache_path,
        device=device,
        cache_batch_size=config.cache_batch_size,
        mixed_precision=config.mixed_precision,
    )
    cache_payload = load_sd_lora_cache(cache_path)

    # Store the exact experiment settings beside the run outputs.
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                **config.__dict__,
                "output_dir": str(output_dir),
                "cache_dir": str(cache_dir),
                "device": str(device),
                "dataset_fingerprint": dataset.fingerprint,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    train_sd_lora(
        config=config,
        cache_payload=cache_payload,
        output_dir=output_dir,
        device=device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
