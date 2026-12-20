"""Run a reproducible demonstration of the six text-to-image project tasks.

The runner never trains a model. It validates local data/configuration, runs
lightweight CLIP/GAN/diffusion inference when the required artifacts exist,
and writes an immutable report and HTML gallery for every invocation.
"""
from __future__ import annotations

import argparse
import gc
import html
import importlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_PROMPT = "A brown dog running through a grassy field at sunset."
DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, distorted, malformed anatomy"
SD15_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
GAN_PROMPTS = (
    "A brown dog running through green grass.",
    "A red bus driving along a city street.",
    "A bowl of fresh fruit on a kitchen table.",
    "A passenger airplane taking off from an airport runway.",
)
CLIP_PROMPTS = (
    "A dog running through a grassy field.",
    "A red bus driving along a city street.",
    "A bowl of fresh fruit on a table.",
    "A passenger airplane at an airport.",
)


class StageSkipped(RuntimeError):
    """Raised when a stage prerequisite is unavailable rather than broken."""


@dataclass
class StageResult:
    task: int
    name: str
    status: str
    message: str
    started_at: str
    finished_at: str
    duration_seconds: float
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ShowcaseSettings:
    output_root: Path
    seed: int
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    guidance_scale: float
    scheduler: str
    image_checks: int
    samples_per_prompt: int
    coco_config: Path
    sd_baseline_config: Path
    gan_baseline_checkpoint: Path | None
    gan_attention_checkpoint: Path | None
    lora_adapter_dir: Path | None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def expand_path(value: str | Path | None) -> Path | None:
    """Expand environment variables, including Windows %NAME% syntax."""
    if value is None or str(value).strip() == "":
        return None
    raw = os.path.expanduser(os.path.expandvars(str(value)))
    # pathlib on non-Windows hosts does not expand %NAME%; supporting it here
    # also makes configuration files portable between Windows and CI.
    import re

    raw = re.sub(
        r"%([A-Za-z_][A-Za-z0-9_]*)%",
        lambda match: os.environ.get(match.group(1), match.group(0)),
        raw,
    )
    path = Path(raw)
    is_windows_drive_path = bool(re.match(r"^[A-Za-z]:[/\\]", raw))
    return path if path.is_absolute() or is_windows_drive_path else (PROJECT_ROOT / path).resolve()


def load_showcase_settings(config_path: Path) -> ShowcaseSettings:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency is in requirements
        raise RuntimeError("PyYAML is required to read configs/showcase.yaml") from exc

    resolved_config = expand_path(config_path)
    if resolved_config is None or not resolved_config.is_file():
        raise FileNotFoundError(f"Showcase config not found: {config_path}")
    raw = yaml.safe_load(resolved_config.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Showcase configuration must be a YAML mapping")
    showcase = raw.get("showcase", {})
    paths = raw.get("artifacts", {})
    if not isinstance(showcase, dict) or not isinstance(paths, dict):
        raise ValueError("'showcase' and 'artifacts' must be YAML mappings")

    output_root = expand_path(showcase.get("output_root", "outputs/project_showcase"))
    coco_config = expand_path(paths.get("coco_config", "configs/coco_caption.yaml"))
    sd_config = expand_path(paths.get("sd_baseline_config", "configs/sd_baseline.yaml"))
    assert output_root is not None and coco_config is not None and sd_config is not None

    baseline_value = paths.get("gan_baseline_checkpoint") or os.environ.get(
        "COCO_TEXT_GAN_V2_BASELINE_CHECKPOINT"
    )
    attention_value = paths.get("gan_attention_checkpoint") or os.environ.get(
        "COCO_TEXT_GAN_V2_ATTENTION_CHECKPOINT"
    )
    adapter_value = (
        paths.get("lora_adapter_dir")
        or os.environ.get("SD15_COCO_LORA_ADAPTER_DIR")
        or str(Path.home() / "sd_lora_runs" / "sd15_coco_lora" / "adapter")
    )

    settings = ShowcaseSettings(
        output_root=output_root,
        seed=int(showcase.get("seed", 42)),
        prompt=str(showcase.get("prompt", DEFAULT_PROMPT)),
        negative_prompt=str(showcase.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT)),
        width=int(showcase.get("width", 512)),
        height=int(showcase.get("height", 512)),
        steps=int(showcase.get("steps", 15)),
        guidance_scale=float(showcase.get("guidance_scale", 7.5)),
        scheduler=str(showcase.get("scheduler", "euler_a")),
        image_checks=int(showcase.get("image_checks", 128)),
        samples_per_prompt=int(showcase.get("samples_per_prompt", 1)),
        coco_config=coco_config,
        sd_baseline_config=sd_config,
        gan_baseline_checkpoint=expand_path(baseline_value),
        gan_attention_checkpoint=expand_path(attention_value),
        lora_adapter_dir=expand_path(adapter_value),
    )
    if settings.width <= 0 or settings.height <= 0 or settings.width % 8 or settings.height % 8:
        raise ValueError("Showcase width and height must be positive multiples of 8")
    if settings.steps <= 0 or settings.image_checks < 0 or settings.samples_per_prompt <= 0:
        raise ValueError("steps/samples_per_prompt must be positive and image_checks non-negative")
    if not settings.prompt.strip():
        raise ValueError("showcase prompt must not be empty")
    return settings


def create_run_directory(output_root: Path) -> tuple[str, Path]:
    """Create a unique run folder; never overwrite a previous showcase."""
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for _ in range(10):
        run_id = f"{timestamp}_{uuid.uuid4().hex[:8]}"
        run_dir = output_root / run_id
        try:
            run_dir.mkdir()
            return run_id, run_dir
        except FileExistsError:  # extremely unlikely, but do not overwrite
            continue
    raise FileExistsError("Could not allocate a unique showcase output directory")


def parse_stage_selection(value: str | None) -> set[int]:
    if value is None:
        return set(range(1, 7))
    if not value.strip():
        raise ValueError("--only must be a comma-separated list of task numbers 1-6")
    try:
        selected = {int(item.strip()) for item in value.split(",") if item.strip()}
    except ValueError as exc:
        raise ValueError("--only must be a comma-separated list of task numbers 1-6") from exc
    if not selected or not selected.issubset(set(range(1, 7))):
        raise ValueError("--only must contain task numbers from 1 through 6")
    return selected


def overall_status(results: list[StageResult]) -> str:
    statuses = {item.status for item in results}
    if "FAIL" in statuses or "INTERRUPTED" in statuses:
        return "FAILED"
    if "PARTIAL" in statuses or "SKIPPED" in statuses:
        return "COMPLETED_WITH_SKIPS"
    return "PASSED"


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_environment(device_request: str) -> dict[str, Any]:
    environment: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device_requested": device_request,
        "packages": {
            name: _version(name)
            for name in ("torch", "torchvision", "transformers", "diffusers", "accelerate", "peft", "datasets", "huggingface-hub", "safetensors", "gradio", "Pillow", "PyYAML", "numpy", "pandas", "matplotlib", "scikit-learn", "wandb", "pytest")
        },
    }
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        git_branch = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        environment["git_commit"] = git_commit.stdout.strip() or None
        environment["git_branch"] = git_branch.stdout.strip() or None
        environment["git_probe_ok"] = git_commit.returncode == 0 and git_branch.returncode == 0
    except Exception as exc:
        environment["git_probe_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import torch

        environment["torch_cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            environment["cuda_device"] = torch.cuda.get_device_name(0)
            environment["cuda_total_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
            )
    except Exception as exc:  # environment report must not mask showcase results
        environment["torch_probe_error"] = f"{type(exc).__name__}: {exc}"
    return environment


def _stage_start(task: int, name: str) -> tuple[float, str]:
    return time.perf_counter(), utc_now()


def _make_result(
    task: int,
    name: str,
    status: str,
    message: str,
    start: float,
    start_iso: str,
    *,
    metrics: dict[str, Any] | None = None,
    artifacts: list[Path | str] | None = None,
    details: dict[str, Any] | None = None,
) -> StageResult:
    finished = time.perf_counter()
    normalized_artifacts = []
    for item in artifacts or []:
        normalized_artifacts.append(str(item))
    return StageResult(
        task=task,
        name=name,
        status=status,
        message=message,
        started_at=start_iso,
        finished_at=utc_now(),
        duration_seconds=round(finished - start, 3),
        metrics=metrics or {},
        artifacts=normalized_artifacts,
        details=details or {},
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _load_project_config(path: Path):
    from src.utils.config import load_config

    return load_config(path)


def _run_task1(settings: ShowcaseSettings, run_dir: Path, image_checks: int, full: bool) -> StageResult:
    start, start_iso = _stage_start(1, "COCO dataset audit and data pipeline")
    try:
        if not settings.coco_config.is_file():
            raise StageSkipped(f"COCO config is missing: {settings.coco_config}")
        config = _load_project_config(settings.coco_config)
        coco = config.coco
        annotation_dir = coco.resolved_annotation_dir
        split_paths = {
            "train": {
                "instances": annotation_dir / "instances_train2017.json",
                "captions": annotation_dir / "captions_train2017.json",
                "images": coco.image_dir_for("train"),
            },
            "validation": {
                "instances": annotation_dir / "instances_val2017.json",
                "captions": annotation_dir / "captions_val2017.json",
                "images": coco.image_dir_for("validation"),
            },
        }
        missing = [
            str(path)
            for paths in split_paths.values()
            for path in paths.values()
            if not path.exists()
        ]
        if missing:
            raise StageSkipped("COCO train/validation assets are unavailable: " + ", ".join(missing))

        if not full:
            metrics = {
                "annotation_files_present": True,
                "train_image_directory_present": True,
                "validation_image_directory_present": True,
                "splits_available": list(split_paths),
                "image_size": coco.image_size,
                "text_model_name": coco.text_model_name,
                "image_checks_planned_per_split": image_checks,
            }
            artifact = run_dir / "dataset" / "preflight.json"
            _write_json(artifact, {"annotation_dir": str(annotation_dir), **metrics})
            return _make_result(1, "COCO dataset audit and data pipeline", "PASS", "COCO train/validation configuration, annotation paths and image directories are present. Quick profile did not parse annotations or decode images.", start, start_iso, metrics=metrics, artifacts=[artifact])

        from PIL import Image
        from src.data.coco_annotations import COCOAnnotationLoader

        split_reports: dict[str, Any] = {}
        total_issues = 0
        for split_index, (split, paths) in enumerate(split_paths.items()):
            loader = COCOAnnotationLoader(paths["instances"], paths["captions"])
            image_records = list(loader.images_by_id.values())
            if image_checks == 0 or image_checks >= len(image_records):
                selected = image_records
                audit_scope = "complete"
            else:
                selected = random.Random(settings.seed + split_index).sample(image_records, image_checks)
                audit_scope = "representative_sample"

            missing_files: list[str] = []
            unreadable_files: list[str] = []
            dimension_mismatches: list[dict[str, Any]] = []
            decoded = 0
            for record in selected:
                file_name = str(record["file_name"])
                image_path = (paths["images"] / file_name).resolve()
                try:
                    image_path.relative_to(paths["images"].resolve())
                except ValueError:
                    unreadable_files.append(f"{file_name}: path escapes image directory")
                    continue
                if not image_path.is_file():
                    missing_files.append(file_name)
                    continue
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                    with Image.open(image_path) as image:
                        actual_size = image.size
                except Exception as exc:
                    unreadable_files.append(f"{file_name}: {type(exc).__name__}: {exc}")
                    continue
                decoded += 1
                expected_size = (int(record["width"]), int(record["height"]))
                if actual_size != expected_size:
                    dimension_mismatches.append({"file_name": file_name, "expected": expected_size, "actual": actual_size})

            issue_count = len(missing_files) + len(unreadable_files) + len(dimension_mismatches)
            total_issues += issue_count
            split_reports[split] = {
                "images": loader.num_images,
                "categories": loader.num_categories,
                "object_annotations": loader.num_annotations,
                "captions": loader.num_captions,
                "images_checked": len(selected),
                "images_decoded": decoded,
                "missing_files": len(missing_files),
                "unreadable_files": len(unreadable_files),
                "dimension_mismatches": len(dimension_mismatches),
                "audit_scope": audit_scope,
                "issues": {
                    "missing_files": missing_files[:100],
                    "unreadable_files": unreadable_files[:100],
                    "dimension_mismatches": dimension_mismatches[:100],
                },
            }

        counts = {
            "train": {key: value for key, value in split_reports["train"].items() if key != "issues"},
            "validation": {key: value for key, value in split_reports["validation"].items() if key != "issues"},
            "total_images_checked": sum(item["images_checked"] for item in split_reports.values()),
            "total_images_decoded": sum(item["images_decoded"] for item in split_reports.values()),
            "total_issues": total_issues,
            "seed": settings.seed,
        }
        complete_scope = all(item["audit_scope"] == "complete" for item in split_reports.values())
        report = {
            "annotation_dir": str(annotation_dir),
            "image_directories": {split: str(paths["images"]) for split, paths in split_paths.items()},
            "splits": split_reports,
            "summary": counts,
            "note": "Representative image samples were checked in both splits; this is not a replacement for the original complete 118,287-train/5,000-validation image audit." if not complete_scope else "All images in both configured COCO splits were selected for decoding and dimension checks.",
        }
        artifact = run_dir / "dataset" / "audit_summary.json"
        _write_json(artifact, report)
        if total_issues:
            return _make_result(1, "COCO dataset audit and data pipeline", "FAIL", f"COCO audit found {total_issues} image-file issue(s) across train/validation.", start, start_iso, metrics=counts, artifacts=[artifact], details={"split_issues": {key: value["issues"] for key, value in split_reports.items()}})
        message = "COCO train/validation annotation structure validated and sampled image files decoded."
        if not complete_scope:
            message += " This showcase used representative samples, not a full dataset re-audit."
        return _make_result(1, "COCO dataset audit and data pipeline", "PASS", message, start, start_iso, metrics=counts, artifacts=[artifact])
    except StageSkipped as exc:
        return _make_result(1, "COCO dataset audit and data pipeline", "SKIPPED", str(exc), start, start_iso)
    except Exception as exc:
        return _make_result(1, "COCO dataset audit and data pipeline", "FAIL", f"{type(exc).__name__}: {exc}", start, start_iso, details={"traceback": traceback.format_exc()})


def _run_task2(settings: ShowcaseSettings, run_dir: Path, full: bool, device: str) -> StageResult:
    start, start_iso = _stage_start(2, "CLIP text preprocessing and encoding")
    try:
        if not settings.coco_config.is_file():
            raise StageSkipped(f"COCO config is missing: {settings.coco_config}")
        config = _load_project_config(settings.coco_config)
        from src.text.tokenizer import CLIPTextTokenizer
        from src.text.clip_encoder import CLIPTextEncoder

        if not full:
            artifact = run_dir / "clip" / "preflight.json"
            metrics = {
                "tokenizer_class_available": CLIPTextTokenizer is not None,
                "encoder_class_available": CLIPTextEncoder is not None,
                "model_name": config.coco.text_model_name,
                "max_length": config.coco.max_caption_length,
                "weights_loaded": False,
            }
            _write_json(artifact, metrics)
            return _make_result(2, "CLIP text preprocessing and encoding", "PASS", "Tokenizer and encoder interfaces imported; quick profile did not download or load model weights.", start, start_iso, metrics=metrics, artifacts=[artifact])

        import torch

        resolved_device = _resolve_torch_device(device, torch)
        tokenizer = CLIPTextTokenizer(model_name=config.coco.text_model_name, max_length=config.coco.max_caption_length)
        encoder = CLIPTextEncoder(model_name=config.coco.text_model_name, device=resolved_device)
        tokenized = tokenizer.tokenize(list(CLIP_PROMPTS))
        with torch.inference_mode():
            encoded = encoder.encode(tokenized)
        embeddings = encoded.embeddings
        expected_shape = (len(CLIP_PROMPTS), config.coco.max_caption_length, encoder.hidden_size)
        if tuple(embeddings.shape) != expected_shape:
            raise RuntimeError(f"Unexpected CLIP embedding shape {tuple(embeddings.shape)}; expected {expected_shape}")
        if not bool(torch.isfinite(embeddings).all().item()):
            raise RuntimeError("CLIP embeddings contain NaN or infinity")
        if embeddings.requires_grad:
            raise RuntimeError("Frozen CLIP encoder unexpectedly returned gradient-tracked embeddings")
        metrics = {
            "model_name": config.coco.text_model_name,
            "device": str(resolved_device),
            "token_ids_shape": list(tokenized.input_ids.shape),
            "attention_mask_shape": list(tokenized.attention_mask.shape),
            "embedding_shape": list(embeddings.shape),
            "hidden_size": encoder.hidden_size,
            "finite": True,
            "requires_grad": bool(embeddings.requires_grad),
            "non_padding_tokens": tokenized.attention_mask.sum(dim=1).tolist(),
        }
        artifact = run_dir / "clip" / "embedding_check.json"
        _write_json(artifact, metrics)
        del encoded, embeddings, encoder, tokenizer, tokenized
        _release_memory(torch)
        return _make_result(2, "CLIP text preprocessing and encoding", "PASS", "CLIP tokenization and frozen text encoding completed with finite, correctly shaped embeddings.", start, start_iso, metrics=metrics, artifacts=[artifact])
    except StageSkipped as exc:
        return _make_result(2, "CLIP text preprocessing and encoding", "SKIPPED", str(exc), start, start_iso)
    except Exception as exc:
        return _make_result(2, "CLIP text preprocessing and encoding", "FAIL", f"{type(exc).__name__}: {exc}", start, start_iso, details={"traceback": traceback.format_exc()})


def _checkpoint_metadata(path: Path, expected_architecture: str) -> dict[str, Any]:
    import torch

    if not path.is_file():
        raise StageSkipped(f"Checkpoint unavailable: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("Checkpoint is not a supported COCO Text-GAN V2 format-version-1 checkpoint")
    if checkpoint.get("architecture") != expected_architecture:
        raise ValueError(f"Expected {expected_architecture!r} checkpoint, found {checkpoint.get('architecture')!r}")
    signature = checkpoint.get("signature")
    if not isinstance(signature, dict):
        raise ValueError("Checkpoint is missing its model signature")
    required = ("latent_dim", "text_embedding_dim", "image_size", "base_channels", "text_model_name", "max_caption_length")
    missing = [key for key in required if key not in signature]
    if missing:
        raise ValueError(f"Checkpoint signature is missing: {', '.join(missing)}")
    return {
        "architecture": checkpoint["architecture"],
        "global_step": checkpoint.get("global_step"),
        "signature": {key: signature[key] for key in required},
        "ema_generator_state_dict": checkpoint.get("ema_generator_state_dict"),
    }


def _encode_gan_prompts(model_name: str, max_length: int, prompts: list[str], device: str):
    import torch
    from src.text.tokenizer import CLIPTextTokenizer
    from src.text.clip_alignment_encoder import CLIPAlignmentEncoder

    resolved_device = _resolve_torch_device(device, torch)
    tokenizer = CLIPTextTokenizer(model_name=model_name, max_length=max_length)
    encoder = CLIPAlignmentEncoder(model_name=model_name, device=resolved_device)
    tokenized = tokenizer.tokenize(prompts)
    with torch.inference_mode():
        features = encoder.encode_text(tokenized).detach().to(device="cpu", dtype=torch.float32)
    del encoder, tokenizer, tokenized
    _release_memory(torch)
    return features


def _save_tensor_grid(
    images,
    prompts: list[str],
    output_path: Path,
    title: str,
    samples_per_prompt: int = 1,
) -> None:
    import torch
    from PIL import Image, ImageDraw, ImageFont

    images = images.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)
    expected_count = len(prompts) * samples_per_prompt
    if images.ndim != 4 or images.shape[0] != expected_count or images.shape[1] != 3:
        raise ValueError(
            f"Expected {expected_count} RGB samples, got shape {tuple(images.shape)}"
        )
    _, _, height, width = images.shape
    margin, title_height, prompt_height, gap = 20, 30, 30, 10
    canvas_width = margin * 2 + samples_per_prompt * width + (samples_per_prompt - 1) * gap
    canvas_height = margin * 2 + title_height + len(prompts) * (prompt_height + height + gap)
    canvas = Image.new("RGB", (canvas_width, canvas_height), (247, 247, 247))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((margin, margin), title, fill=(20, 20, 20), font=font)
    y = margin + title_height
    for prompt_index, prompt in enumerate(prompts):
        draw.text((margin, y), prompt[:180], fill=(35, 35, 35), font=font)
        y += prompt_height
        for sample_index in range(samples_per_prompt):
            image_index = prompt_index * samples_per_prompt + sample_index
            array = (
                images[image_index]
                .mul(255)
                .round()
                .to(torch.uint8)
                .permute(1, 2, 0)
                .contiguous()
                .numpy()
            )
            x = margin + sample_index * (width + gap)
            canvas.paste(Image.fromarray(array, mode="RGB"), (x, y))
        y += height + gap
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)


def _run_gan_task(
    task: int,
    architecture: str,
    checkpoint_path: Path | None,
    settings: ShowcaseSettings,
    run_dir: Path,
    device: str,
    feature_cache: dict[tuple[str, int, tuple[str, ...]], Any],
) -> StageResult:
    name = "COCO text-conditioned GAN baseline" if architecture == "baseline" else "Attention-enhanced COCO text GAN"
    start, start_iso = _stage_start(task, name)
    try:
        if checkpoint_path is None:
            env_name = "COCO_TEXT_GAN_V2_BASELINE_CHECKPOINT" if architecture == "baseline" else "COCO_TEXT_GAN_V2_ATTENTION_CHECKPOINT"
            raise StageSkipped(f"No {architecture} checkpoint configured. Set artifacts.{ 'gan_baseline_checkpoint' if architecture == 'baseline' else 'gan_attention_checkpoint' } in configs/showcase.yaml or {env_name}.")
        if not checkpoint_path.is_file():
            raise StageSkipped(f"{architecture.title()} checkpoint is unavailable: {checkpoint_path}")
        import torch
        from src.models.coco_text_gan_v2 import COCOTextGANGeneratorV2

        metadata = _checkpoint_metadata(checkpoint_path, architecture)
        signature = metadata["signature"]
        checkpoint_step = metadata.get("global_step")
        prompts = list(GAN_PROMPTS)
        cache_key = (str(signature["text_model_name"]), int(signature["max_caption_length"]), tuple(prompts))
        if cache_key not in feature_cache:
            features = _encode_gan_prompts(cache_key[0], cache_key[1], prompts, device)
            feature_cache[cache_key] = features
        text_features_cpu = feature_cache[cache_key]

        resolved_device = _resolve_torch_device(device, torch)
        generator = COCOTextGANGeneratorV2(
            latent_dim=int(signature["latent_dim"]),
            text_embedding_dim=int(signature["text_embedding_dim"]),
            image_size=int(signature["image_size"]),
            base_channels=int(signature["base_channels"]),
            use_attention=(architecture == "attention"),
        ).to(resolved_device)
        state_dict = metadata.get("ema_generator_state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError("Checkpoint does not contain ema_generator_state_dict")
        generator.load_state_dict(state_dict, strict=True)
        del state_dict, metadata
        generator.eval()
        for parameter in generator.parameters():
            parameter.requires_grad_(False)

        noise_generator = torch.Generator(device="cpu")
        noise_generator.manual_seed(settings.seed)
        sample_count = len(prompts) * settings.samples_per_prompt
        noise = torch.randn(sample_count, int(signature["latent_dim"]), generator=noise_generator, device="cpu").to(resolved_device)
        text_features = text_features_cpu.to(resolved_device).repeat_interleave(settings.samples_per_prompt, dim=0)
        with torch.inference_mode():
            generated = generator(noise, text_features).detach().cpu()
        artifact = run_dir / ("gan_baseline" if architecture == "baseline" else "gan_attention") / "samples.png"
        _save_tensor_grid(
            generated,
            prompts,
            artifact,
            f"COCO Text-GAN V2 / {architecture} / step {checkpoint_step}",
            samples_per_prompt=settings.samples_per_prompt,
        )
        metrics = {
            "architecture": architecture,
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_step": checkpoint_step,
            "image_size": int(signature["image_size"]),
            "latent_dim": int(signature["latent_dim"]),
            "text_embedding_dim": int(signature["text_embedding_dim"]),
            "base_channels": int(signature["base_channels"]),
            "prompts": prompts,
            "samples_per_prompt": settings.samples_per_prompt,
            "seed": settings.seed,
            "quality_claim": "Inference execution only. This result does not imply high semantic image quality.",
        }
        metadata_path = artifact.with_name("metadata.json")
        _write_json(metadata_path, metrics)
        del generator, noise, text_features, generated
        _release_memory(torch)
        return _make_result(task, name, "PASS", f"Loaded the saved {architecture} EMA generator and generated a fixed-seed sample grid.", start, start_iso, metrics=metrics, artifacts=[artifact, metadata_path])
    except StageSkipped as exc:
        return _make_result(task, name, "SKIPPED", str(exc), start, start_iso)
    except Exception as exc:
        return _make_result(task, name, "FAIL", f"{type(exc).__name__}: {exc}", start, start_iso, details={"traceback": traceback.format_exc()})


def _resolve_torch_device(requested: str, torch):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return device


def _release_memory(torch) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_task5(settings: ShowcaseSettings, run_dir: Path, device: str, full: bool) -> tuple[StageResult, Any | None]:
    start, start_iso = _stage_start(5, "Stable Diffusion 1.5 and COCO LoRA")
    base_status = "SKIPPED"
    lora_status = "SKIPPED"
    details: dict[str, Any] = {}
    artifacts: list[Path] = []
    try:
        if not settings.sd_baseline_config.is_file():
            raise StageSkipped(f"Stable Diffusion config is unavailable: {settings.sd_baseline_config}")
        config = _load_project_config(settings.sd_baseline_config)
        from app.gradio_app import SD15_MODEL_ID
        model_id = SD15_MODEL_ID
        adapter_dir = settings.lora_adapter_dir
        weight_path = adapter_dir / "pytorch_lora_weights.safetensors" if adapter_dir else None
        adapter_available = bool(weight_path and weight_path.is_file())
        details["base_model_id"] = model_id
        details["adapter_dir"] = str(adapter_dir) if adapter_dir else None
        details["adapter_weight_present"] = adapter_available
        if not full:
            base_status = "PASS"
            lora_status = "PASS" if adapter_available else "SKIPPED"
            metrics = {
                "base_model_id": model_id,
                "base_model_weights_loaded": False,
                "adapter_dir": str(adapter_dir) if adapter_dir else None,
                "adapter_weight_present": adapter_available,
                "generation_settings": {
                    "width": settings.width,
                    "height": settings.height,
                    "steps": settings.steps,
                    "guidance_scale": settings.guidance_scale,
                    "scheduler": settings.scheduler,
                    "seed": settings.seed,
                },
            }
            artifact = run_dir / "diffusion" / "preflight.json"
            _write_json(artifact, metrics)
            status = "PARTIAL" if lora_status == "SKIPPED" else "PASS"
            message = "Base SD 1.5 configuration validated. " + ("COCO LoRA adapter files are present." if adapter_available else "COCO LoRA is skipped because adapter weights are unavailable.")
            return _make_result(5, "Stable Diffusion 1.5 and COCO LoRA", status, message, start, start_iso, metrics=metrics, artifacts=[artifact], details={"base": base_status, "lora": lora_status}), None

        import torch
        from src.utils.config import InferenceConfig
        from src.inference.diffusion_pipeline import StableDiffusionGenerator
        from src.inference.sd_lora_pipeline import StableDiffusionLoRAGenerator

        resolved_device = _resolve_torch_device(device, torch)
        stage_dir = run_dir / "diffusion"
        stage_dir.mkdir(parents=True, exist_ok=True)
        base_dir = stage_dir / "base"
        base_dir.mkdir(parents=True, exist_ok=True)

        base_generator = StableDiffusionGenerator(
            config=InferenceConfig(
                pretrained_model_id=model_id,
                device=str(resolved_device),
                default_scheduler=settings.scheduler,
                output_dir=str(base_dir),
            )
        )
        base_image, base_metadata = base_generator.generate_image(
            prompt=settings.prompt,
            negative_prompt=settings.negative_prompt,
            width=settings.width,
            height=settings.height,
            num_inference_steps=settings.steps,
            guidance_scale=settings.guidance_scale,
            seed=settings.seed,
            scheduler=settings.scheduler,
        )
        base_image_path = base_dir / "image.png"
        base_image.save(base_image_path, format="PNG")
        base_metadata_path = base_dir / "metadata.json"
        _write_json(base_metadata_path, base_metadata)
        artifacts.extend([base_image_path, base_metadata_path])
        details["base"] = {"status": "PASS", "metadata": base_metadata}
        base_status = "PASS"
        del base_generator, base_image
        _release_memory(torch)

        if adapter_available:
            lora_dir = stage_dir / "coco_lora"
            lora_dir.mkdir(parents=True, exist_ok=True)
            lora_generator = StableDiffusionLoRAGenerator(
                pretrained_model_id=model_id,
                adapter_dir=adapter_dir,
                device=str(resolved_device),
                default_scheduler=settings.scheduler,
                output_dir=str(lora_dir),
            )
            lora_image, lora_metadata = lora_generator.generate_image(
                prompt=settings.prompt,
                negative_prompt=settings.negative_prompt,
                width=settings.width,
                height=settings.height,
                num_inference_steps=settings.steps,
                guidance_scale=settings.guidance_scale,
                seed=settings.seed,
                scheduler=settings.scheduler,
                lora_scale=1.0,
            )
            lora_image_path = lora_dir / "image.png"
            lora_image.save(lora_image_path, format="PNG")
            lora_metadata_path = lora_dir / "metadata.json"
            _write_json(lora_metadata_path, lora_metadata)
            artifacts.extend([lora_image_path, lora_metadata_path])
            details["lora"] = {"status": "PASS", "metadata": lora_metadata}
            lora_status = "PASS"
            del lora_generator, lora_image
            _release_memory(torch)
        else:
            lora_status = "SKIPPED"
            details["lora"] = {
                "status": "SKIPPED",
                "reason": f"Adapter weights not found: {weight_path}",
            }
        metrics = {
            "base_model_id": model_id,
            "base_status": base_status,
            "lora_status": lora_status,
            "paired_settings": {
                "prompt": settings.prompt,
                "negative_prompt": settings.negative_prompt,
                "width": settings.width,
                "height": settings.height,
                "steps": settings.steps,
                "guidance_scale": settings.guidance_scale,
                "scheduler": settings.scheduler,
                "seed": settings.seed,
                "lora_scale": 1.0,
            },
            "quality_claim": "This demonstrates inference execution only. Model quality is evaluated separately.",
        }
        metadata_path = stage_dir / "task5_summary.json"
        _write_json(metadata_path, metrics)
        artifacts.append(metadata_path)
        status = "PASS" if lora_status == "PASS" else "PARTIAL"
        message = "Base and COCO LoRA generations completed with matched settings." if status == "PASS" else "Base SD 1.5 generation completed; LoRA comparison was skipped because the adapter was unavailable."
        return _make_result(5, "Stable Diffusion 1.5 and COCO LoRA", status, message, start, start_iso, metrics=metrics, artifacts=artifacts, details=details), None
    except StageSkipped as exc:
        return _make_result(5, "Stable Diffusion 1.5 and COCO LoRA", "SKIPPED", str(exc), start, start_iso, details=details), None
    except Exception as exc:
        details["error"] = f"{type(exc).__name__}: {exc}"
        details["traceback"] = traceback.format_exc()
        return _make_result(5, "Stable Diffusion 1.5 and COCO LoRA", "FAIL", details["error"], start, start_iso, artifacts=artifacts, details=details), None


def _run_task6(settings: ShowcaseSettings, run_dir: Path, device: str):
    start, start_iso = _stage_start(6, "Gradio application integration")
    try:
        config = _load_project_config(settings.sd_baseline_config)
        from app.gradio_app import (
            DEVICE_CHOICES,
            LORA_MODEL_CHOICE,
            MODEL_CHOICES,
            SD15_MODEL_ID,
            StableDiffusionUI,
        )
        if "Stable Diffusion 2.1" in MODEL_CHOICES:
            raise RuntimeError("SD 2.1 is still registered in the Gradio model selector")
        if not MODEL_CHOICES or any(value != SD15_MODEL_ID for value in MODEL_CHOICES.values()):
            raise RuntimeError("Gradio base model choices are inconsistent with the SD 1.5 release model")
        if not isinstance(LORA_MODEL_CHOICE, str) or not LORA_MODEL_CHOICE.strip() or not DEVICE_CHOICES:
            raise RuntimeError("Gradio backend/device registry is incomplete")
        ui = StableDiffusionUI(base_config=config.inference)
        interface = ui.create_interface()
        # Queue configuration is built but never launched unless the user asks.
        interface = interface.queue(max_size=2, default_concurrency_limit=1)
        metrics = {
            "base_model_choices": list(MODEL_CHOICES),
            "lora_choice": LORA_MODEL_CHOICE,
            "visible_model_choices": list(MODEL_CHOICES) + [LORA_MODEL_CHOICE],
            "device_choices": list(DEVICE_CHOICES),
            "queue_max_size": 2,
            "default_concurrency_limit": 1,
            "public_share_enabled": False,
            "model_weights_loaded": False,
        }
        artifact = run_dir / "gradio" / "preflight.json"
        _write_json(artifact, metrics)
        return _make_result(6, "Gradio application integration", "PASS", "Gradio Blocks interface constructed; backend registry and serialized queue configuration validated. Model weights were not loaded by this stage.", start, start_iso, metrics=metrics, artifacts=[artifact]), interface
    except Exception as exc:
        return _make_result(6, "Gradio application integration", "FAIL", f"{type(exc).__name__}: {exc}", start, start_iso, details={"traceback": traceback.format_exc()}), None


def _write_environment(run_dir: Path, device: str) -> dict[str, Any]:
    environment = collect_environment(device)
    _write_json(run_dir / "environment.json", environment)
    return environment


def _write_markdown_summary(run_dir: Path, run_id: str, profile: str, results: list[StageResult], environment: dict[str, Any], status: str) -> None:
    lines = [
        f"# Text-to-Image Project Showcase: {run_id}",
        "",
        f"- **Profile:** {profile}",
        f"- **Overall status:** {status}",
        f"- **Generated:** {utc_now()}",
        f"- **Python:** {environment.get('python')}",
        f"- **Device requested:** {environment.get('device_requested')}",
        "",
        "## Six-task results",
        "",
        "| Task | Stage | Status | Duration | Result |",
        "|---:|---|---|---:|---|",
    ]
    for item in results:
        safe_message = item.message.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {item.task} | {item.name} | **{item.status}** | {item.duration_seconds:.2f}s | {safe_message} |")
    lines.extend(["", "## Important interpretation", "", "A PASS means that the stage's declared execution or validation completed. It does not claim that a generative model produces high-quality or semantically correct images. SKIPPED stages had unavailable prerequisites or were excluded by `--only`. PARTIAL means that a composite task completed only some of its required subchecks.", "", "## Generated artifacts", ""])
    for item in results:
        for artifact in item.artifacts:
            try:
                relative = Path(artifact).resolve().relative_to(run_dir.resolve())
                lines.append(f"- Task {item.task}: `{relative.as_posix()}`")
            except ValueError:
                lines.append(f"- Task {item.task}: `{artifact}`")
    lines.append("")
    (run_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _write_gallery(run_dir: Path, results: list[StageResult]) -> Path:
    image_extensions = {".png", ".jpg", ".jpeg", ".webp"}
    images = sorted(path for path in run_dir.rglob("*") if path.is_file() and path.suffix.lower() in image_extensions)
    cards = []
    for image_path in images:
        relative = image_path.relative_to(run_dir).as_posix()
        escaped = html.escape(relative, quote=True)
        title = html.escape(image_path.stem.replace("_", " "))
        cards.append(
            f'<article class="card"><a href="{escaped}" target="_blank"><img src="{escaped}" loading="lazy" alt="{title}"></a><p>{title}</p><code>{escaped}</code></article>'
        )
    status_rows = "".join(
        f'<tr><td>{item.task}</td><td>{html.escape(item.name)}</td><td class="{item.status.lower()}">{item.status}</td><td>{html.escape(item.message)}</td></tr>'
        for item in results
    )
    document = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Text-to-Image Project Showcase</title><style>
:root{color-scheme:light dark;font-family:system-ui,Segoe UI,sans-serif}body{max-width:1200px;margin:32px auto;padding:0 20px;line-height:1.5}h1,h2{line-height:1.2}.meta{opacity:.75}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:18px}.card{border:1px solid #8886;border-radius:12px;padding:12px;min-width:0}.card img{display:block;width:100%;height:auto;aspect-ratio:1/1;object-fit:contain;background:#7772;border-radius:8px}.card code{overflow-wrap:anywhere;font-size:12px}.pass{color:#269b5b}.fail{color:#e05252}.skipped{color:#b98b2f}.partial{color:#b98b2f}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:9px;border-bottom:1px solid #8885;vertical-align:top}
</style></head><body><h1>Text-to-Image Project Showcase</h1><p class="meta">Generated locally from saved model artifacts. See <a href="summary.md">summary.md</a> and <a href="summary.json">summary.json</a> for execution details.</p>
<h2>Stage results</h2><table><thead><tr><th>Task</th><th>Stage</th><th>Status</th><th>Result</th></tr></thead><tbody>""" + status_rows + """</tbody></table>
<h2>Generated images</h2><div class="grid">""" + ("".join(cards) if cards else "<p>No images were generated in this run.</p>") + """</div></body></html>"""
    path = run_dir / "gallery" / "index.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return path


def _print_stage(result: StageResult) -> None:
    print(f"[{result.status:11}] Task {result.task}: {result.name} ({result.duration_seconds:.2f}s)")
    print(f"              {result.message}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Demonstrate and validate all six text-to-image project tasks.")
    parser.add_argument("--profile", choices=("quick", "full"), default="quick", help="quick checks config/code/artifact presence; full runs real data/model inference")
    parser.add_argument("--config", type=Path, default=Path("configs/showcase.yaml"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--image-checks", type=int, default=None, help="number of COCO images to decode per split; 0 checks all train/validation images")
    parser.add_argument("--gan-baseline-checkpoint", type=Path, default=None)
    parser.add_argument("--gan-attention-checkpoint", type=Path, default=None)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--only", type=str, default=None, help="comma-separated task numbers, e.g. 1,2,6")
    parser.add_argument("--launch-ui", action="store_true", help="launch Gradio after showcase report is written (full profile only)")
    return parser


def run_showcase(args: argparse.Namespace) -> tuple[int, Path, list[StageResult]]:
    if args.launch_ui and args.profile != "full":
        raise ValueError("--launch-ui is supported only with --profile full")
    selected = parse_stage_selection(args.only)
    if args.launch_ui and 6 not in selected:
        raise ValueError("--launch-ui requires Task 6 to be included in --only")
    settings = load_showcase_settings(args.config)
    if args.output_root is not None:
        settings = ShowcaseSettings(**{**asdict(settings), "output_root": expand_path(args.output_root)})
    if args.image_checks is not None:
        if args.image_checks < 0:
            raise ValueError("--image-checks must be non-negative")
        settings = ShowcaseSettings(**{**asdict(settings), "image_checks": args.image_checks})
    if args.gan_baseline_checkpoint is not None:
        settings = ShowcaseSettings(**{**asdict(settings), "gan_baseline_checkpoint": expand_path(args.gan_baseline_checkpoint)})
    if args.gan_attention_checkpoint is not None:
        settings = ShowcaseSettings(**{**asdict(settings), "gan_attention_checkpoint": expand_path(args.gan_attention_checkpoint)})
    if args.adapter_dir is not None:
        settings = ShowcaseSettings(**{**asdict(settings), "lora_adapter_dir": expand_path(args.adapter_dir)})
    run_id, run_dir = create_run_directory(settings.output_root)
    environment = _write_environment(run_dir, args.device)
    print(f"Showcase run: {run_id}")
    print(f"Profile: {args.profile} | Device: {args.device}")
    print(f"Output: {run_dir}")

    results: list[StageResult] = []
    interface = None
    feature_cache: dict[tuple[str, int, tuple[str, ...]], Any] = {}
    tasks: list[tuple[int, Callable[[], Any]]] = [
        (1, lambda: _run_task1(settings, run_dir, settings.image_checks, args.profile == "full")),
        (2, lambda: _run_task2(settings, run_dir, args.profile == "full", args.device)),
        (3, lambda: _run_gan_task(3, "baseline", settings.gan_baseline_checkpoint, settings, run_dir, args.device, feature_cache) if args.profile == "full" else _quick_gan_check(3, "baseline", settings.gan_baseline_checkpoint, run_dir)),
        (4, lambda: _run_gan_task(4, "attention", settings.gan_attention_checkpoint, settings, run_dir, args.device, feature_cache) if args.profile == "full" else _quick_gan_check(4, "attention", settings.gan_attention_checkpoint, run_dir)),
        (5, lambda: _run_task5(settings, run_dir, args.device, args.profile == "full")),
        (6, lambda: _run_task6(settings, run_dir, args.device)),
    ]
    interrupted = False
    try:
        for task_number, execute in tasks:
            if task_number not in selected:
                now = utc_now()
                result = StageResult(task_number, f"Task {task_number} (not selected)", "SKIPPED", "Excluded by --only.", now, now, 0.0)
            else:
                print(f"\n--- TASK {task_number}/6 ---")
                execution = execute()
                if isinstance(execution, tuple):
                    result, auxiliary = execution
                    if task_number == 6:
                        interface = auxiliary
                else:
                    result = execution
            results.append(result)
            _print_stage(result)
    except KeyboardInterrupt:
        interrupted = True
        now = utc_now()
        results.append(StageResult(0, "Showcase interruption", "INTERRUPTED", "Execution was interrupted by the user. Completed stage artifacts have been preserved.", now, now, 0.0))
    finally:
        feature_cache.clear()
        try:
            import torch
            _release_memory(torch)
        except Exception:
            pass
        status = overall_status(results)
        summary = {
            "run_id": run_id,
            "profile": args.profile,
            "overall_status": status,
            "generated_at": utc_now(),
            "project_root": str(PROJECT_ROOT),
            "settings": {
                "seed": settings.seed,
                "prompt": settings.prompt,
                "width": settings.width,
                "height": settings.height,
                "steps": settings.steps,
                "guidance_scale": settings.guidance_scale,
                "scheduler": settings.scheduler,
                "image_checks": settings.image_checks,
                "gan_baseline_checkpoint": str(settings.gan_baseline_checkpoint) if settings.gan_baseline_checkpoint else None,
                "gan_attention_checkpoint": str(settings.gan_attention_checkpoint) if settings.gan_attention_checkpoint else None,
                "lora_adapter_dir": str(settings.lora_adapter_dir) if settings.lora_adapter_dir else None,
            },
            "environment": environment,
            "stages": [asdict(item) for item in results],
        }
        _write_json(run_dir / "summary.json", summary)
        _write_markdown_summary(run_dir, run_id, args.profile, results, environment, status)
        gallery = _write_gallery(run_dir, results)
        print("\n=== SHOWCASE SUMMARY ===")
        print(f"Overall: {status}")
        print(f"Summary: {run_dir / 'summary.md'}")
        print(f"Gallery: {gallery}")
    if args.launch_ui and interface is not None and not interrupted:
        print("Launching Gradio. Press Ctrl+C in this terminal to stop it.")
        interface.launch(share=False)
    selected_results = [item for item in results if item.task in selected]
    selected_stages_complete = all(item.status == "PASS" for item in selected_results)
    exit_code = 130 if interrupted else (0 if selected_stages_complete else 1)
    return exit_code, run_dir, results


def _quick_gan_check(task: int, architecture: str, checkpoint_path: Path | None, run_dir: Path) -> StageResult:
    name = "COCO text-conditioned GAN baseline" if architecture == "baseline" else "Attention-enhanced COCO text GAN"
    start, start_iso = _stage_start(task, name)
    try:
        importlib.import_module("src.models.coco_text_gan_v2")
        if checkpoint_path is None:
            env_name = "COCO_TEXT_GAN_V2_BASELINE_CHECKPOINT" if architecture == "baseline" else "COCO_TEXT_GAN_V2_ATTENTION_CHECKPOINT"
            raise StageSkipped(f"No {architecture} checkpoint configured. Supply it in configs/showcase.yaml, via --gan-{architecture}-checkpoint, or {env_name}.")
        if not checkpoint_path.is_file():
            raise StageSkipped(f"Checkpoint unavailable: {checkpoint_path}")
        artifact = run_dir / ("gan_baseline" if architecture == "baseline" else "gan_attention") / "preflight.json"
        metrics = {"architecture": architecture, "checkpoint": str(checkpoint_path.resolve()), "checkpoint_present": True, "weights_loaded": False}
        _write_json(artifact, metrics)
        return _make_result(task, name, "PASS", "Model implementation imported and configured checkpoint file exists. Quick profile did not load weights or generate images.", start, start_iso, metrics=metrics, artifacts=[artifact])
    except StageSkipped as exc:
        return _make_result(task, name, "SKIPPED", str(exc), start, start_iso)
    except Exception as exc:
        return _make_result(task, name, "FAIL", f"{type(exc).__name__}: {exc}", start, start_iso, details={"traceback": traceback.format_exc()})


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code, _, _ = run_showcase(args)
        return code
    except Exception as exc:
        print(f"Showcase could not start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
