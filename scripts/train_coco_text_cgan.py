from __future__ import annotations

import argparse
import csv
import dataclasses
import json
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

from src.data.resumable_random_sampler import ResumableRandomSampler
from src.models.coco_text_cgan import (
    COCOTextCGANDiscriminator,
    COCOTextCGANGenerator,
)
from src.models.coco_text_cgan_attention import (
    COCOAttentionTextCGANDiscriminator,
    COCOAttentionTextCGANGenerator,
)
from src.training.coco_text_cgan_trainer import COCOTextCGANTrainer
from src.training.caption_mismatch import build_mismatched_caption_indices


METRIC_NAMES = (
    "generator_loss",
    "discriminator_loss",
    "discriminator_real_loss",
    "discriminator_fake_loss",
    "discriminator_mismatch_loss",
    "discriminator_real_probability",
    "discriminator_fake_probability",
    "discriminator_mismatch_probability",
    "generator_fake_probability",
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


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _safe_run_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", value):
        raise ValueError(
            "run-name must be 1-80 characters using letters, numbers, dot, underscore or hyphen"
        )
    if value in {".", ".."}:
        raise ValueError("run-name cannot be a relative path")
    return value


def build_models(
    architecture: str,
    *,
    latent_dim: int,
    text_embedding_dim: int,
    condition_dim: int,
    image_size: int,
    image_range: str,
    base_channels: int,
    seed: int,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Build a baseline or attention model with matched shared initial weights.

    Generator and discriminator initialization use separate deterministic
    seeds. The attention model's additional parameters therefore do not alter
    the initialization of the shared generator/discriminator baseline layers.
    The global RNG is reset afterwards so both architectures also start their
    stochastic latent-noise stream from the same seed.
    """
    if architecture == "baseline":
        generator_type = COCOTextCGANGenerator
        discriminator_type = COCOTextCGANDiscriminator
    elif architecture == "attention":
        generator_type = COCOAttentionTextCGANGenerator
        discriminator_type = COCOAttentionTextCGANDiscriminator
    else:
        raise ValueError("architecture must be 'baseline' or 'attention'")

    set_seed(seed)
    generator = generator_type(
        latent_dim=latent_dim,
        text_embedding_dim=text_embedding_dim,
        condition_dim=condition_dim,
        image_size=image_size,
        num_channels=3,
        base_channels=base_channels,
        image_range=image_range,
    )

    set_seed(seed + 1)
    discriminator = discriminator_type(
        text_embedding_dim=text_embedding_dim,
        image_size=image_size,
        num_channels=3,
        base_channels=base_channels,
    )

    set_seed(seed + 2)
    return generator, discriminator


def _tensor_to_pil(image: torch.Tensor, image_range: str) -> Image.Image:
    image = image.detach().to(device="cpu", dtype=torch.float32)
    if image_range == "minus_one_one":
        image = (image + 1.0) / 2.0
    image = image.clamp(0.0, 1.0)
    array = (
        image.mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .contiguous()
        .numpy()
    )
    return Image.fromarray(array, mode="RGB")


def save_sample_grid(
    real_images: torch.Tensor,
    generated_images: torch.Tensor,
    captions: list[str],
    output_path: Path,
    *,
    image_range: str,
) -> None:
    """Save a side-by-side real/generated grid for fixed validation captions."""
    if real_images.ndim != 4 or generated_images.ndim != 4:
        raise ValueError("real_images and generated_images must be BCHW tensors")
    if real_images.shape != generated_images.shape:
        raise ValueError("real and generated image batches must have equal shapes")
    if real_images.shape[1] != 3:
        raise ValueError("sample images must have three RGB channels")
    if len(captions) != real_images.shape[0]:
        raise ValueError("caption count must match the image batch size")
    if image_range not in ("zero_one", "minus_one_one"):
        raise ValueError("unsupported image_range")

    count, _, height, width = real_images.shape
    margin = 16
    gap = 12
    title_height = 28
    prompt_height = 34
    row_gap = 14
    canvas_width = margin * 2 + width * 2 + gap
    canvas_height = (
        margin * 2
        + title_height
        + count * (prompt_height + height)
        + max(0, count - 1) * row_gap
    )

    canvas = Image.new("RGB", (canvas_width, canvas_height), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((margin, margin), "Real COCO image", fill=(25, 25, 25), font=font)
    draw.text(
        (margin + width + gap, margin),
        "Generated image",
        fill=(25, 25, 25),
        font=font,
    )

    y = margin + title_height
    for index, caption in enumerate(captions):
        safe_caption = " ".join(str(caption).split())
        wrapped = textwrap.wrap(safe_caption, width=82, break_long_words=True)
        prompt_text = "Prompt: " + (wrapped[0] if wrapped else "")
        if len(wrapped) > 1:
            prompt_text += " " + wrapped[1]
        draw.text((margin, y), prompt_text, fill=(50, 50, 50), font=font)
        y += prompt_height
        canvas.paste(_tensor_to_pil(real_images[index], image_range), (margin, y))
        canvas.paste(
            _tensor_to_pil(generated_images[index], image_range),
            (margin + width + gap, y),
        )
        y += height
        if index < count - 1:
            y += row_gap

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)


def generate_fixed_samples(
    generator: torch.nn.Module,
    fixed_noise: torch.Tensor,
    text_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
    real_images: torch.Tensor,
    captions: list[str],
    output_path: Path,
    *,
    image_range: str,
) -> None:
    was_training = generator.training
    generator.eval()
    try:
        with torch.inference_mode():
            generated = generator(
                fixed_noise,
                text_embeddings,
                attention_mask,
            )
    finally:
        generator.train(was_training)

    save_sample_grid(
        real_images,
        generated,
        captions,
        output_path,
        image_range=image_range,
    )


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def _checkpoint_payload(
    *,
    architecture: str,
    global_step: int,
    model_signature: dict[str, Any],
    trainer: COCOTextCGANTrainer,
    sampler: ResumableRandomSampler,
) -> dict[str, Any]:
    return {
        "format_version": 3,
        "architecture": architecture,
        "global_step": global_step,
        "model_signature": model_signature,
        "generator_state_dict": trainer.generator.state_dict(),
        "discriminator_state_dict": trainer.discriminator.state_dict(),
        "generator_optimizer_state_dict": trainer.generator_optimizer.state_dict(),
        "discriminator_optimizer_state_dict": trainer.discriminator_optimizer.state_dict(),
        "sampler_state": sampler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
    }


def _load_checkpoint(
    path: Path,
    *,
    architecture: str,
    model_signature: dict[str, Any],
    trainer: COCOTextCGANTrainer,
    sampler: ResumableRandomSampler,
    device: torch.device,
) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("format_version") != 3:
        raise ValueError("Unsupported checkpoint format version")
    if checkpoint.get("architecture") != architecture:
        raise ValueError("Checkpoint architecture does not match this run")
    if checkpoint.get("model_signature") != model_signature:
        raise ValueError("Checkpoint model/data signature does not match this run")

    trainer.generator.load_state_dict(checkpoint["generator_state_dict"])
    trainer.discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    trainer.generator_optimizer.load_state_dict(
        checkpoint["generator_optimizer_state_dict"]
    )
    trainer.discriminator_optimizer.load_state_dict(
        checkpoint["discriminator_optimizer_state_dict"]
    )
    sampler.load_state_dict(checkpoint["sampler_state"])

    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    saved_cuda_states = checkpoint.get("cuda_rng_state_all", [])
    if device.type == "cuda" and saved_cuda_states:
        if len(saved_cuda_states) != torch.cuda.device_count():
            raise ValueError(
                "Checkpoint CUDA device count differs from the current machine"
            )
        torch.cuda.set_rng_state_all(saved_cuda_states)

    global_step = checkpoint.get("global_step")
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        raise ValueError("Checkpoint global_step is invalid")
    return global_step


def _save_metadata(
    path: Path,
    *,
    architecture: str,
    model_signature: dict[str, Any],
    seed: int,
    batch_size: int,
    max_steps: int,
    generator_learning_rate: float,
    discriminator_learning_rate: float,
    beta1: float,
    beta2: float,
) -> None:
    metadata = {
        "architecture": architecture,
        "model_signature": model_signature,
        "seed": seed,
        "batch_size": batch_size,
        "initial_max_steps_target": max_steps,
        "generator_learning_rate": generator_learning_rate,
        "discriminator_learning_rate": discriminator_learning_rate,
        "adam_beta1": beta1,
        "adam_beta2": beta2,
        "text_conditioning": "CLIP token features with masked-mean pooling",
        "discriminator_objective": (
            "matched real pairs positive; generated and mismatched real pairs negative"
        ),
        "normalization": "GroupNorm (no running statistics)",
        "attention_variant": (
            "spatial self-attention in generator and discriminator"
            if architecture == "attention"
            else "none"
        ),
    }
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _truncate_metrics_after_step(path: Path, completed_step: int) -> None:
    """Remove rows written after the most recent durable checkpoint."""
    if not path.exists():
        return
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    kept = [row for row in rows if int(row["step"]) <= completed_step]
    fields = ["step", "session_elapsed_seconds", *METRIC_NAMES]
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)
    temporary_path.replace(path)


def _append_metrics(path: Path, row: dict[str, Any]) -> None:
    fields = ["step", "session_elapsed_seconds", *METRIC_NAMES]
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a bounded COCO text-CGAN training experiment. "
            "Use the same seed and settings for baseline/attention comparisons."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("configs/coco_caption.yaml"))
    parser.add_argument("--architecture", choices=("baseline", "attention"), default="attention")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Must be at least 2 to construct mismatched-caption negatives.",
    )
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=100,
                        help="Total target optimizer steps, not epochs (default: 100).")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--sample-every", type=int, default=50,
                        help="Set to 0 to save only the initial and final sample grids.")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--sample-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=Path.home() / "coco_text_cgan_runs")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from RUN_DIR/checkpoint_latest.pt.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Keep optional Hugging Face/data dependencies lazy so --help and pure
    # experiment utilities can be used without loading model dependencies.
    from src.data.coco_dataloader import build_coco_dataloader
    from src.text.clip_encoder import CLIPTextEncoder
    from src.text.tokenizer import CLIPTextTokenizer
    from src.utils.config import load_config
    for name, value in (
        ("batch-size", args.batch_size),
        ("base-channels", args.base_channels),
        ("max-steps", args.max_steps),
        ("save-every", args.save_every),
        ("log-every", args.log_every),
        ("sample-count", args.sample_count),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if args.batch_size < 2:
        raise ValueError(
            "batch-size must be at least 2 because the discriminator is "
            "trained with mismatched real-image/caption negative pairs"
        )
    if args.sample_every < 0:
        raise ValueError("sample-every cannot be negative")

    config = load_config(args.config)
    seed = config.training.seed if args.seed is None else args.seed
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    device = resolve_device(args.device)
    if args.resume and not args.run_name:
        raise ValueError("--resume requires the original --run-name")
    run_name = args.run_name or (
        f"{args.architecture}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    run_name = _safe_run_name(run_name)
    run_dir = args.output_root / run_name
    checkpoint_path = run_dir / "checkpoint_latest.pt"

    if args.resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"--resume was requested but no checkpoint exists at {checkpoint_path}"
            )
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(
                f"Run directory is not empty: {run_dir}. Choose another --run-name or use --resume."
            )
        run_dir.mkdir(parents=True, exist_ok=True)

    coco_config = dataclasses.replace(
        config.coco,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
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

    pending_sampler: ResumableRandomSampler | None = None

    def sampler_factory(dataset: Any) -> ResumableRandomSampler:
        nonlocal pending_sampler
        pending_sampler = ResumableRandomSampler(dataset, seed=seed)
        return pending_sampler

    train_loader = build_coco_dataloader(
        coco_config,
        "train",
        tokenizer,
        shuffle=None,
        seed=seed,
        # Every training batch must contain at least two examples so we can
        # create true cross-image caption mismatches. The dropped tail is at
        # most batch_size - 1 examples per sampler pass.
        drop_last=True,
        sampler_factory=sampler_factory,
    )
    sampler = pending_sampler
    if sampler is None:
        raise RuntimeError("training sampler was not created")

    validation_config = dataclasses.replace(
        coco_config,
        batch_size=args.sample_count,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    validation_loader = build_coco_dataloader(
        validation_config,
        "validation",
        tokenizer,
        shuffle=False,
        seed=seed,
    )
    fixed_validation_batch = next(iter(validation_loader))
    fixed_text = encoder.encode(fixed_validation_batch["tokenized_text"])
    fixed_real_images = fixed_validation_batch["images"]
    fixed_captions = list(fixed_validation_batch["captions"])
    prompt_ledger = {
        "image_ids": [int(value) for value in fixed_validation_batch["image_ids"]],
        "caption_ids": [int(value) for value in fixed_validation_batch["caption_ids"]],
        "captions": fixed_captions,
    }
    prompt_ledger_path = run_dir / "fixed_validation_prompts.json"
    if prompt_ledger_path.exists():
        previous_prompts = json.loads(prompt_ledger_path.read_text(encoding="utf-8"))
        if previous_prompts != prompt_ledger:
            raise ValueError(
                "Fixed validation prompts differ from the existing run. "
                "Check dataset/config consistency before resuming."
            )
    else:
        prompt_ledger_path.write_text(
            json.dumps(prompt_ledger, indent=2), encoding="utf-8"
        )

    generator, discriminator = build_models(
        args.architecture,
        latent_dim=config.model.latent_dim,
        text_embedding_dim=encoder.hidden_size,
        condition_dim=config.model.embedding_dim,
        image_size=coco_config.image_size,
        image_range=coco_config.image_range,
        base_channels=args.base_channels,
        seed=seed,
    )
    generator_learning_rate = config.training.learning_rate
    discriminator_learning_rate = config.training.learning_rate * 0.5
    trainer = COCOTextCGANTrainer(
        generator=generator,
        discriminator=discriminator,
        device=device,
        noise_dim=config.model.latent_dim,
        generator_learning_rate=generator_learning_rate,
        discriminator_learning_rate=discriminator_learning_rate,
        beta1=config.training.beta1,
        beta2=config.training.beta2,
    )

    model_signature = {
        "base_channels": args.base_channels,
        "normalization": "groupnorm_v1",
        "latent_dim": config.model.latent_dim,
        "condition_dim": config.model.embedding_dim,
        "text_embedding_dim": encoder.hidden_size,
        "image_size": coco_config.image_size,
        "num_channels": 3,
        "image_range": coco_config.image_range,
        "text_model_name": coco_config.text_model_name,
        "max_caption_length": coco_config.max_caption_length,
        "batch_size": args.batch_size,
        "sample_count": args.sample_count,
        "seed": seed,
        "generator_learning_rate": generator_learning_rate,
        "discriminator_learning_rate": discriminator_learning_rate,
        "adam_beta1": config.training.beta1,
        "adam_beta2": config.training.beta2,
        "train_pair_count": len(train_loader.dataset),
        "mismatched_caption_negatives": True,
    }

    global_step = 0
    if args.resume:
        global_step = _load_checkpoint(
            checkpoint_path,
            architecture=args.architecture,
            model_signature=model_signature,
            trainer=trainer,
            sampler=sampler,
            device=device,
        )
        _truncate_metrics_after_step(run_dir / "metrics.csv", global_step)
        print(f"Resumed {args.architecture} run at step {global_step}")
        if global_step >= args.max_steps:
            raise ValueError(
                f"Checkpoint is already at step {global_step}; max-steps must be larger to continue"
            )
    else:
        _save_metadata(
            run_dir / "run_config.json",
            architecture=args.architecture,
            model_signature=model_signature,
            seed=seed,
            batch_size=args.batch_size,
            max_steps=args.max_steps,
            generator_learning_rate=generator_learning_rate,
            discriminator_learning_rate=discriminator_learning_rate,
            beta1=config.training.beta1,
            beta2=config.training.beta2,
        )

    fixed_noise_generator = torch.Generator(device="cpu")
    fixed_noise_generator.manual_seed(seed + 10_003)
    # Repeat one latent vector across all fixed prompts. This isolates the
    # effect of changing the caption during visual prompt-sensitivity checks.
    fixed_noise = torch.randn(
        1,
        config.model.latent_dim,
        generator=fixed_noise_generator,
        device="cpu",
    ).repeat(args.sample_count, 1).to(device)
    fixed_embeddings = fixed_text.embeddings.to(device)
    fixed_mask = fixed_text.attention_mask.to(device)

    if not args.resume:
        initial_payload = _checkpoint_payload(
            architecture=args.architecture,
            global_step=0,
            model_signature=model_signature,
            trainer=trainer,
            sampler=sampler,
        )
        _atomic_torch_save(initial_payload, checkpoint_path)

    sample_dir = run_dir / "samples"
    initial_or_resume_sample = sample_dir / f"step_{global_step:08d}.png"
    if not initial_or_resume_sample.exists():
        generate_fixed_samples(
            trainer.generator,
            fixed_noise,
            fixed_embeddings,
            fixed_mask,
            fixed_real_images,
            fixed_captions,
            initial_or_resume_sample,
            image_range=coco_config.image_range,
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    metrics_path = run_dir / "metrics.csv"
    rolling_metrics: dict[str, deque[float]] = {
        name: deque(maxlen=args.log_every) for name in METRIC_NAMES
    }
    start_time = time.perf_counter()
    data_iterator = iter(train_loader)

    print("=== COCO TEXT-CGAN TRAINING ===")
    print(f"Architecture: {args.architecture}")
    print(f"Device: {device}")
    print(f"Run directory: {run_dir.resolve()}")
    print(f"Train image-caption pairs: {len(train_loader.dataset):,}")
    print(f"Validation prompts: {len(fixed_captions)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Base channels: {args.base_channels}")
    print(f"Target total steps: {args.max_steps}")
    print(f"Starting at step: {global_step}")
    print(f"Generator LR: {generator_learning_rate:g}")
    print(f"Discriminator LR: {discriminator_learning_rate:g}")
    print("CLIP encoder: frozen, features computed online per batch")
    print("Discriminator: matched real pairs + generated and mismatched-pair negatives")
    print()

    step_in_progress = False
    skipped_mismatch_batches = 0
    consecutive_mismatch_skips = 0
    try:
        while global_step < args.max_steps:
            try:
                batch = next(data_iterator)
            except StopIteration:
                data_iterator = iter(train_loader)
                batch = next(data_iterator)

            try:
                mismatch_indices_cpu = build_mismatched_caption_indices(
                    batch["image_ids"]
                )
            except ValueError as error:
                # A rare batch can contain too many captions from the same
                # COCO image to form a valid one-to-one negative assignment.
                # Skip it rather than train on a false negative.
                skipped_mismatch_batches += 1
                consecutive_mismatch_skips += 1
                if consecutive_mismatch_skips >= 100:
                    raise RuntimeError(
                        "100 consecutive batches could not form valid "
                        "mismatched-caption pairs; check image_ids in the loader"
                    ) from error
                continue

            consecutive_mismatch_skips = 0
            step_in_progress = True
            encoded = encoder.encode(batch["tokenized_text"])
            mismatch_indices = mismatch_indices_cpu.to(
                device=encoded.embeddings.device
            )
            mismatched_embeddings = encoded.embeddings.index_select(
                0, mismatch_indices
            )
            mismatched_attention_mask = encoded.attention_mask.index_select(
                0, mismatch_indices.to(device=encoded.attention_mask.device)
            )
            metrics = trainer.train_step(
                batch["images"],
                encoded.embeddings,
                encoded.attention_mask,
                mismatched_text_embeddings=mismatched_embeddings,
                mismatched_attention_mask=mismatched_attention_mask,
            )
            if not all(np.isfinite(value) for value in metrics.values()):
                raise FloatingPointError(
                    f"Non-finite training metric at step {global_step + 1}: {metrics}"
                )

            global_step += 1
            step_in_progress = False
            elapsed = time.perf_counter() - start_time
            for name in METRIC_NAMES:
                rolling_metrics[name].append(metrics[name])
            _append_metrics(
                metrics_path,
                {"step": global_step, "session_elapsed_seconds": round(elapsed, 3), **metrics},
            )

            if global_step % args.log_every == 0 or global_step == args.max_steps:
                averages = {
                    name: sum(values) / len(values)
                    for name, values in rolling_metrics.items()
                    if values
                }
                summary = " | ".join(
                    f"{name}={averages[name]:.4f}"
                    for name in ("generator_loss", "discriminator_loss")
                )
                print(f"Step {global_step:06d}/{args.max_steps:06d} | {summary}")

            should_sample = (
                args.sample_every > 0 and global_step % args.sample_every == 0
            ) or global_step == args.max_steps
            if should_sample:
                sample_path = sample_dir / f"step_{global_step:08d}.png"
                generate_fixed_samples(
                    trainer.generator,
                    fixed_noise,
                    fixed_embeddings,
                    fixed_mask,
                    fixed_real_images,
                    fixed_captions,
                    sample_path,
                    image_range=coco_config.image_range,
                )
                print(f"  Saved fixed-prompt samples: {sample_path}")

            should_checkpoint = (
                global_step % args.save_every == 0
                or global_step == args.max_steps
            )
            if should_checkpoint:
                payload = _checkpoint_payload(
                    architecture=args.architecture,
                    global_step=global_step,
                    model_signature=model_signature,
                    trainer=trainer,
                    sampler=sampler,
                )
                _atomic_torch_save(payload, checkpoint_path)
                print(f"  Saved checkpoint: {checkpoint_path}")

    except KeyboardInterrupt:
        if step_in_progress:
            print(
                "\nInterrupt occurred during an optimizer update. "
                "The last durable checkpoint is preserved; the interrupted "
                "partial update is not saved."
            )
        else:
            print("\nInterrupt received. Saving the latest completed training step.")
            payload = _checkpoint_payload(
                architecture=args.architecture,
                global_step=global_step,
                model_signature=model_signature,
                trainer=trainer,
                sampler=sampler,
            )
            _atomic_torch_save(payload, checkpoint_path)
            print(f"Saved checkpoint at step {global_step}: {checkpoint_path}")

    elapsed_total = time.perf_counter() - start_time
    if device.type == "cuda":
        peak_memory_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        print(f"Peak allocated CUDA memory during training: {peak_memory_mib:.1f} MiB")
    print(f"Completed at step: {global_step}")
    print(f"Skipped batches without valid caption mismatches: {skipped_mismatch_batches}")
    print(f"Elapsed training time: {elapsed_total:.1f} seconds")
    print(f"Metrics: {metrics_path}")
    print(f"Samples: {sample_dir}")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
