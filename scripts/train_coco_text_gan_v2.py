from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import json
import math
import random
import re
import time
import textwrap
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.models.coco_text_gan_v2 import (
    COCOTextGANDiscriminatorV2,
    COCOTextGANGeneratorV2,
)
from src.text.clip_alignment_encoder import CLIPAlignmentEncoder
from src.training.coco_text_gan_trainer_v2 import COCOTextGANTrainerV2


FORMAT_VERSION = 1
METRIC_NAMES = (
    "generator_loss",
    "discriminator_loss",
    "generator_adversarial_loss",
    "generator_discriminator_alignment_loss",
    "generator_clip_pair_loss",
    "generator_clip_contrastive_loss",
    "discriminator_global_hinge_loss",
    "discriminator_patch_hinge_loss",
    "discriminator_alignment_loss",
    "discriminator_match_retrieval_accuracy",
    "clip_match_retrieval_accuracy",
    "clip_pair_cosine_similarity",
    "discriminator_real_score",
    "discriminator_fake_score",
    "discriminator_positive_similarity",
    "discriminator_hard_negative_similarity",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def safe_run_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", value):
        raise ValueError("run-name must use 1-80 letters, numbers, dot, underscore or hyphen")
    if value in {".", ".."}:
        raise ValueError("run-name cannot be a relative path")
    return value


def build_models(
    architecture: str,
    *,
    latent_dim: int,
    text_embedding_dim: int,
    image_size: int,
    base_channels: int,
    seed: int,
) -> tuple[COCOTextGANGeneratorV2, COCOTextGANDiscriminatorV2]:
    if architecture not in {"baseline", "attention"}:
        raise ValueError("architecture must be 'baseline' or 'attention'")
    use_attention = architecture == "attention"

    # Reset between model constructions. Attention modules are instantiated
    # after the shared layers in each class, preserving shared initial weights.
    set_seed(seed)
    generator = COCOTextGANGeneratorV2(
        latent_dim=latent_dim,
        text_embedding_dim=text_embedding_dim,
        image_size=image_size,
        base_channels=base_channels,
        use_attention=use_attention,
    )
    set_seed(seed + 1)
    discriminator = COCOTextGANDiscriminatorV2(
        text_embedding_dim=text_embedding_dim,
        image_size=image_size,
        base_channels=base_channels,
        use_attention=use_attention,
    )
    set_seed(seed + 2)
    return generator, discriminator


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        source_params = dict(model.named_parameters())
        for name, ema_parameter in ema_model.named_parameters():
            ema_parameter.lerp_(source_params[name].detach(), 1.0 - decay)
        source_buffers = dict(model.named_buffers())
        for name, ema_buffer in ema_model.named_buffers():
            if name in source_buffers:
                ema_buffer.copy_(source_buffers[name])


def _to_pil(image: torch.Tensor) -> Image.Image:
    image = image.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)
    array = image.mul(255.0).round().to(torch.uint8).permute(1, 2, 0).contiguous().numpy()
    return Image.fromarray(array, mode="RGB")


def save_sample_grid(
    real_images: torch.Tensor,
    generated_images: torch.Tensor,
    captions: list[str],
    output_path: Path,
) -> None:
    if real_images.ndim != 4 or generated_images.shape != real_images.shape:
        raise ValueError("real and generated images must have identical BCHW shapes")
    if len(captions) != real_images.shape[0]:
        raise ValueError("caption count must match sample count")
    count, _, height, width = real_images.shape
    margin, title_height, prompt_height, row_gap, gap = 16, 28, 36, 12, 12
    canvas = Image.new(
        "RGB",
        (margin * 2 + width * 2 + gap, margin * 2 + title_height + count * (prompt_height + height) + (count - 1) * row_gap),
        (245, 245, 245),
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((margin, margin), "Real COCO image", fill=(20, 20, 20), font=font)
    draw.text((margin + width + gap, margin), "Generated image (EMA)", fill=(20, 20, 20), font=font)
    y = margin + title_height
    for index, caption in enumerate(captions):
        wrapped = textwrap.wrap(" ".join(caption.split()), width=150, break_long_words=True)
        prompt = "Prompt: " + (wrapped[0] if wrapped else "")
        draw.text((margin, y), prompt[:220], fill=(40, 40, 40), font=font)
        y += prompt_height
        canvas.paste(_to_pil(real_images[index]), (margin, y))
        canvas.paste(_to_pil(generated_images[index]), (margin + width + gap, y))
        y += height + (row_gap if index < count - 1 else 0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)


@torch.inference_mode()
def generate_samples(
    generator: COCOTextGANGeneratorV2,
    noise: torch.Tensor,
    text_features: torch.Tensor,
) -> torch.Tensor:
    was_training = generator.training
    generator.eval()
    try:
        return generator(noise, text_features).detach()
    finally:
        generator.train(was_training)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def checkpoint_payload(
    *,
    architecture: str,
    global_step: int,
    signature: dict[str, Any],
    trainer: COCOTextGANTrainerV2,
    ema_generator: COCOTextGANGeneratorV2,
    sampler: ResumableRandomSampler,
) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "architecture": architecture,
        "global_step": global_step,
        "signature": signature,
        "generator_state_dict": trainer.generator.state_dict(),
        "ema_generator_state_dict": ema_generator.state_dict(),
        "discriminator_state_dict": trainer.discriminator.state_dict(),
        "generator_optimizer_state_dict": trainer.generator_optimizer.state_dict(),
        "discriminator_optimizer_state_dict": trainer.discriminator_optimizer.state_dict(),
        "sampler_state": sampler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
    }


def restore_checkpoint(
    path: Path,
    *,
    architecture: str,
    signature: dict[str, Any],
    trainer: COCOTextGANTrainerV2,
    ema_generator: COCOTextGANGeneratorV2,
    sampler: ResumableRandomSampler,
    device: torch.device,
) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError("checkpoint format is incompatible with COCO Text-GAN V2")
    if checkpoint.get("architecture") != architecture:
        raise ValueError("checkpoint architecture does not match")
    if checkpoint.get("signature") != signature:
        raise ValueError("checkpoint model/data signature does not match this run")

    trainer.generator.load_state_dict(checkpoint["generator_state_dict"])
    ema_generator.load_state_dict(checkpoint["ema_generator_state_dict"])
    trainer.discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    trainer.generator_optimizer.load_state_dict(checkpoint["generator_optimizer_state_dict"])
    trainer.discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer_state_dict"])
    sampler.load_state_dict(checkpoint["sampler_state"])

    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if device.type == "cuda" and checkpoint.get("cuda_rng_state_all"):
        saved = checkpoint["cuda_rng_state_all"]
        if len(saved) != torch.cuda.device_count():
            raise ValueError("checkpoint CUDA device count differs from current machine")
        torch.cuda.set_rng_state_all(saved)
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])

    step = checkpoint.get("global_step")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("checkpoint global_step is invalid")
    return step


def append_metrics(path: Path, row: dict[str, Any]) -> None:
    fields = ["step", "elapsed_seconds", *METRIC_NAMES]
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in fields})


def truncate_metrics_after_step(path: Path, completed_step: int) -> None:
    """Drop metric rows written after the last durable checkpoint."""
    if not path.exists():
        return
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    fields = ["step", "elapsed_seconds", *METRIC_NAMES]
    kept = [row for row in rows if int(row["step"]) <= completed_step]
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CLIP-guided COCO text-GAN with optional spatial self-attention."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/coco_caption.yaml"))
    parser.add_argument("--architecture", choices=("baseline", "attention"), required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--sample-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--sample-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--output-root", type=Path, default=Path.home() / "coco_text_gan_runs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name, value in (
        ("batch-size", args.batch_size),
        ("base-channels", args.base_channels),
        ("max-steps", args.max_steps),
        ("save-every", args.save_every),
        ("sample-every", args.sample_every),
        ("log-every", args.log_every),
        ("sample-count", args.sample_count),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if args.batch_size < 2:
        raise ValueError("batch-size must be at least 2 for contrastive negatives")
    if not 0.0 < args.ema_decay < 1.0:
        raise ValueError("ema-decay must be in (0, 1)")

    from src.data.coco_dataloader import build_coco_dataloader
    from src.utils.config import load_config
    from src.text.tokenizer import CLIPTextTokenizer
    from src.data.resumable_random_sampler import ResumableRandomSampler

    run_name = safe_run_name(args.run_name)
    device = resolve_device(args.device)
    set_seed(args.seed)
    config = load_config(args.config)
    if config.coco.image_range != "zero_one":
        raise ValueError("COCO Text-GAN V2 requires coco.image_range: zero_one")
    coco_config = dataclasses.replace(
        config.coco,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    run_dir = args.output_root / run_name
    checkpoint_path = run_dir / "checkpoint_latest.pt"
    if args.resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"resume checkpoint not found: {checkpoint_path}")
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(f"run directory already contains files: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = CLIPTextTokenizer(
        model_name=coco_config.text_model_name,
        max_length=coco_config.max_caption_length,
    )
    clip = CLIPAlignmentEncoder(
        model_name=coco_config.text_model_name,
        device=device,
    )

    pending_sampler: ResumableRandomSampler | None = None

    def sampler_factory(dataset: Any) -> ResumableRandomSampler:
        nonlocal pending_sampler
        pending_sampler = ResumableRandomSampler(dataset, seed=args.seed)
        return pending_sampler

    train_loader = build_coco_dataloader(
        coco_config,
        "train",
        tokenizer,
        shuffle=None,
        seed=args.seed,
        drop_last=True,
        sampler_factory=sampler_factory,
    )
    sampler = pending_sampler
    if sampler is None:
        raise RuntimeError("resumable sampler was not created")

    # COCO has five captions per image. Read enough initial validation rows to
    # select distinct image IDs, avoiding a fixed prompt grid of five captions
    # describing the same photograph.
    validation_config = dataclasses.replace(
        coco_config,
        batch_size=max(args.sample_count * 5, args.sample_count),
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    validation_loader = build_coco_dataloader(
        validation_config, "validation", tokenizer, shuffle=False, seed=args.seed
    )
    validation_candidates = next(iter(validation_loader))
    selected: list[int] = []
    seen_image_ids: set[int] = set()
    for index, image_id in enumerate(validation_candidates["image_ids"].tolist()):
        if image_id not in seen_image_ids:
            seen_image_ids.add(image_id)
            selected.append(index)
        if len(selected) >= args.sample_count:
            break
    if len(selected) != args.sample_count:
        raise RuntimeError("could not collect enough distinct validation images")
    selected_indices = torch.tensor(selected, dtype=torch.long)
    fixed_real_images = validation_candidates["images"].index_select(0, selected_indices)
    fixed_captions = [validation_candidates["captions"][index] for index in selected]
    fixed_image_ids = validation_candidates["image_ids"].index_select(0, selected_indices)
    fixed_text_all = clip.encode_text(validation_candidates["tokenized_text"])
    fixed_text = fixed_text_all.index_select(0, selected_indices.to(fixed_text_all.device))

    prompt_ledger = {
        "image_ids": [int(value) for value in fixed_image_ids.tolist()],
        "captions": fixed_captions,
        "text_model": coco_config.text_model_name,
        "conditioning": "CLIP projected text_embeds in shared CLIP image-text space",
    }
    prompt_path = run_dir / "fixed_validation_prompts.json"
    if prompt_path.exists():
        if json.loads(prompt_path.read_text(encoding="utf-8")) != prompt_ledger:
            raise ValueError("fixed validation prompts differ from the saved run")
    else:
        prompt_path.write_text(json.dumps(prompt_ledger, indent=2), encoding="utf-8")

    generator, discriminator = build_models(
        args.architecture,
        latent_dim=config.model.latent_dim,
        text_embedding_dim=clip.projection_dim,
        image_size=coco_config.image_size,
        base_channels=args.base_channels,
        seed=args.seed,
    )
    generator.to(device)
    ema_generator = copy.deepcopy(generator).to(device).eval()
    for parameter in ema_generator.parameters():
        parameter.requires_grad_(False)

    trainer = COCOTextGANTrainerV2(
        generator,
        discriminator,
        clip,
        device=device,
        generator_learning_rate=0.0001,
        discriminator_learning_rate=0.0002,
        discriminator_alignment_weight=1.0,
        generator_alignment_weight=0.5,
        clip_pair_weight=2.0,
        clip_contrastive_weight=0.5,
    )

    signature = {
        "architecture": args.architecture,
        "model_version": "coco_text_gan_v2_residual_clip_guided",
        "base_channels": args.base_channels,
        "latent_dim": config.model.latent_dim,
        "text_embedding_dim": clip.projection_dim,
        "image_size": coco_config.image_size,
        "image_range": coco_config.image_range,
        "text_model_name": coco_config.text_model_name,
        "max_caption_length": coco_config.max_caption_length,
        "batch_size": args.batch_size,
        "generator_learning_rate": 0.0001,
        "discriminator_learning_rate": 0.0002,
        "seed": args.seed,
        "train_pair_count": len(train_loader.dataset),
        "losses": {
            "discriminator": "global+patch hinge + multi-positive image-text contrastive",
            "generator": "global+patch adversarial + discriminator alignment + frozen CLIP image-text guidance",
            "clip_pair_weight": 2.0,
            "clip_contrastive_weight": 0.5,
            "generator_alignment_weight": 0.5,
            "discriminator_alignment_weight": 1.0,
        },
        "ema_decay": args.ema_decay,
    }

    global_step = 0
    if args.resume:
        global_step = restore_checkpoint(
            checkpoint_path,
            architecture=args.architecture,
            signature=signature,
            trainer=trainer,
            ema_generator=ema_generator,
            sampler=sampler,
            device=device,
        )
        truncate_metrics_after_step(run_dir / "metrics.csv", global_step)
        if global_step >= args.max_steps:
            raise ValueError("checkpoint is already at or beyond max-steps")
        print(f"Resumed {args.architecture} from step {global_step}")
    else:
        metadata = {
            "architecture": args.architecture,
            "signature": signature,
            "max_steps_target": args.max_steps,
            "clip_text_projection": "CLIPTextModelWithProjection.text_embeds",
            "clip_image_projection": "CLIPVisionModelWithProjection.image_embeds",
            "normalization": "GroupNorm generator; GroupNorm + spectral normalization discriminator",
            "ema_decay": args.ema_decay,
        }
        (run_dir / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    noise_generator = torch.Generator(device="cpu")
    noise_generator.manual_seed(args.seed + 100_003)
    fixed_noise = torch.randn(
        1, config.model.latent_dim, generator=noise_generator, device="cpu"
    ).repeat(args.sample_count, 1).to(device)
    fixed_text = fixed_text.to(device)
    fixed_real_images = fixed_real_images.to(device)

    sample_dir = run_dir / "samples"
    initial_sample_path = sample_dir / f"step_{global_step:08d}.png"
    if not initial_sample_path.exists():
        generated = generate_samples(ema_generator, fixed_noise, fixed_text)
        save_sample_grid(fixed_real_images, generated, fixed_captions, initial_sample_path)

    if not args.resume:
        atomic_torch_save(
            checkpoint_payload(
                architecture=args.architecture,
                global_step=0,
                signature=signature,
                trainer=trainer,
                ema_generator=ema_generator,
                sampler=sampler,
            ),
            checkpoint_path,
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    metrics_path = run_dir / "metrics.csv"
    rolling = {name: deque(maxlen=args.log_every) for name in METRIC_NAMES}
    start_time = time.perf_counter()
    iterator = iter(train_loader)

    print("=== COCO TEXT-GAN V2 TRAINING ===")
    print(f"Architecture: {args.architecture}")
    print(f"Device: {device}")
    print(f"Run directory: {run_dir.resolve()}")
    print(f"Training image-caption pairs: {len(train_loader.dataset):,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Image size: {coco_config.image_size}x{coco_config.image_size}")
    print(f"CLIP shared projection dimension: {clip.projection_dim}")
    print(f"Max optimizer steps: {args.max_steps}")
    print(f"Starting step: {global_step}")
    print("Objective: hinge GAN + multi-positive image-text alignment + frozen CLIP image guidance")
    print()

    try:
        while global_step < args.max_steps:
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                batch = next(iterator)

            text_features = clip.encode_text(batch["tokenized_text"])
            metrics = trainer.train_step(
                batch["images"],
                text_features,
                batch["image_ids"],
            )
            global_step += 1
            elapsed = time.perf_counter() - start_time
            for name in METRIC_NAMES:
                rolling[name].append(metrics[name])
            append_metrics(
                metrics_path,
                {"step": global_step, "elapsed_seconds": round(elapsed, 3), **metrics},
            )
            update_ema(ema_generator, trainer.generator, args.ema_decay)

            if global_step % args.log_every == 0 or global_step == args.max_steps:
                averages = {
                    name: sum(values) / len(values)
                    for name, values in rolling.items()
                    if values
                }
                print(
                    f"Step {global_step:06d}/{args.max_steps:06d} | "
                    f"G={averages['generator_loss']:.3f} "
                    f"D={averages['discriminator_loss']:.3f} "
                    f"D-match-acc={averages['discriminator_match_retrieval_accuracy']:.3f} "
                    f"CLIP-acc={averages['clip_match_retrieval_accuracy']:.3f} "
                    f"CLIP-cos={averages['clip_pair_cosine_similarity']:.3f}"
                )

            if global_step % args.sample_every == 0 or global_step == args.max_steps:
                sample_path = sample_dir / f"step_{global_step:08d}.png"
                generated = generate_samples(ema_generator, fixed_noise, fixed_text)
                save_sample_grid(fixed_real_images, generated, fixed_captions, sample_path)
                print(f"  Saved EMA validation grid: {sample_path}")

            if global_step % args.save_every == 0 or global_step == args.max_steps:
                atomic_torch_save(
                    checkpoint_payload(
                        architecture=args.architecture,
                        global_step=global_step,
                        signature=signature,
                        trainer=trainer,
                        ema_generator=ema_generator,
                        sampler=sampler,
                    ),
                    checkpoint_path,
                )
                print(f"  Saved checkpoint: {checkpoint_path}")

    except KeyboardInterrupt:
        print("\nInterrupt received. Saving the last completed optimizer step.")
        atomic_torch_save(
            checkpoint_payload(
                architecture=args.architecture,
                global_step=global_step,
                signature=signature,
                trainer=trainer,
                ema_generator=ema_generator,
                sampler=sampler,
            ),
            checkpoint_path,
        )

    elapsed_total = time.perf_counter() - start_time
    if device.type == "cuda":
        print(f"Peak allocated CUDA memory: {torch.cuda.max_memory_allocated(device) / (1024**2):.1f} MiB")
    print(f"Completed at step: {global_step}")
    print(f"Elapsed time: {elapsed_total:.1f} seconds")
    print(f"Metrics: {metrics_path}")
    print(f"Samples: {sample_dir}")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
