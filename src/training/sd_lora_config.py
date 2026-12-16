from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path
from typing import Any

import yaml


@dataclasses.dataclass(frozen=True)
class SDLoRAConfig:
    """Typed settings for the COCO / Stable Diffusion 1.5 LoRA experiment."""

    experiment_name: str = "sd15_coco_lora"
    pretrained_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    model_revision: str | None = None
    coco_config: str = "configs/coco_caption.yaml"
    output_dir: str = ""
    cache_dir: str = ""
    resolution: int = 256
    max_train_samples: int = 5000
    cache_batch_size: int = 1
    batch_size: int = 1
    max_train_steps: int = 2000
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    lr_warmup_steps: int = 100
    rank: int = 4
    lora_alpha: int = 4
    lora_dropout: float = 0.0
    save_every_steps: int = 500
    max_grad_norm: float = 1.0
    seed: int = 42
    mixed_precision: str = "fp16"
    gradient_checkpointing: bool = True
    use_xformers_if_available: bool = True

    def validate(self) -> None:
        if not isinstance(self.experiment_name, str) or not self.experiment_name.strip():
            raise ValueError("experiment_name cannot be empty")
        if any(part in self.experiment_name for part in ("..", "/", "\\")):
            raise ValueError("experiment_name must be a simple directory name")
        if not isinstance(self.pretrained_model_id, str) or not self.pretrained_model_id.strip():
            raise ValueError("pretrained_model_id cannot be empty")
        if self.model_revision is not None and (
            not isinstance(self.model_revision, str) or not self.model_revision.strip()
        ):
            raise ValueError("model_revision must be None or a non-empty string")
        if (
            isinstance(self.resolution, bool)
            or not isinstance(self.resolution, int)
            or self.resolution < 64
            or self.resolution % 8 != 0
        ):
            raise ValueError("resolution must be an integer >= 64 and divisible by 8")
        integer_fields = (
            "max_train_samples", "cache_batch_size", "batch_size", "max_train_steps",
            "gradient_accumulation_steps", "rank", "lora_alpha", "save_every_steps",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.lr_warmup_steps, bool)
            or not isinstance(self.lr_warmup_steps, int)
            or self.lr_warmup_steps < 0
        ):
            raise ValueError("lr_warmup_steps must be a non-negative integer")
        if self.lr_warmup_steps >= self.max_train_steps:
            raise ValueError("lr_warmup_steps must be smaller than max_train_steps")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        for name in ("learning_rate", "lora_dropout", "max_grad_norm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive number")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError("lora_dropout must be in [0, 1)")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be a finite positive number")
        if self.mixed_precision not in {"no", "fp16"}:
            raise ValueError("mixed_precision must be 'no' or 'fp16'")
        if not isinstance(self.gradient_checkpointing, bool) or not isinstance(self.use_xformers_if_available, bool):
            raise ValueError("gradient_checkpointing and use_xformers_if_available must be booleans")
        if not isinstance(self.coco_config, str) or not self.coco_config.strip():
            raise ValueError("coco_config cannot be empty")
        if not isinstance(self.output_dir, str) or not isinstance(self.cache_dir, str):
            raise ValueError("output_dir and cache_dir must be strings")

    def resolved_output_dir(self) -> Path:
        configured = os.path.expandvars(self.output_dir).strip()
        if configured:
            return Path(configured).expanduser().resolve()
        return (Path.home() / "sd_lora_runs" / self.experiment_name).resolve()

    def resolved_cache_dir(self) -> Path:
        configured = os.path.expandvars(self.cache_dir).strip()
        if configured:
            return Path(configured).expanduser().resolve()
        return self.resolved_output_dir() / "cache"


def load_sd_lora_config(path: str | Path) -> SDLoRAConfig:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"LoRA config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("LoRA config must contain a YAML mapping")

    valid = {field.name for field in dataclasses.fields(SDLoRAConfig)}
    unknown = set(raw) - valid
    if unknown:
        raise ValueError(f"Unknown LoRA config keys: {sorted(unknown)}")

    config = SDLoRAConfig(**raw)
    config.validate()
    return config


def override_config(config: SDLoRAConfig, **overrides: Any) -> SDLoRAConfig:
    valid = {field.name for field in dataclasses.fields(SDLoRAConfig)}
    unknown = set(overrides) - valid
    if unknown:
        raise ValueError(f"Unknown LoRA config overrides: {sorted(unknown)}")
    clean = {key: value for key, value in overrides.items() if value is not None}
    updated = dataclasses.replace(config, **clean)
    updated.validate()
    return updated
