"""Config loading: YAML files -> typed dataclasses.

Design:
    Every experiment is defined by a YAML file in configs/. We parse it into
    nested dataclasses instead of leaving it as a raw dict, so that:
      - typos in config keys raise an error immediately instead of silently
        returning None deep inside a training loop
      - editors/IDEs can autocomplete config.model.hidden_dim
      - defaults are explicit and documented in one place (this file)

    As new milestones add new components (GAN configs, diffusion fine-tuning
    configs, etc.), extend these dataclasses rather than passing raw dicts
    around. Keep this file as the single source of truth for what a valid
    config looks like.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any

import yaml


@dataclasses.dataclass
class DataConfig:
    dataset_name: str = "oxford-102-flowers"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    image_size: int = 64
    batch_size: int = 32
    num_workers: int = 4


@dataclasses.dataclass
class COCODataConfig:
    """Paths and batching/preprocessing settings for COCO 2017 captions."""

    annotation_dir: str = ""
    train_image_dir: str = ""
    validation_image_dir: str = ""
    image_size: int = 256
    image_range: str = "zero_one"
    text_model_name: str = "openai/clip-vit-base-patch32"
    batch_size: int = 4
    num_workers: int = 0
    pin_memory: bool = False
    max_caption_length: int = 77

    def __post_init__(self) -> None:
        for name in (
            "annotation_dir",
            "train_image_dir",
            "validation_image_dir",
        ):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")

        for name in ("image_size", "batch_size", "max_caption_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        if isinstance(self.num_workers, bool) or not isinstance(
            self.num_workers, int
        ):
            raise TypeError("num_workers must be an integer")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if not isinstance(self.pin_memory, bool):
            raise TypeError("pin_memory must be a boolean")
        if self.image_range not in ("zero_one", "minus_one_one"):
            raise ValueError(
                "image_range must be 'zero_one' or 'minus_one_one'"
            )
        if (
            not isinstance(self.text_model_name, str)
            or not self.text_model_name.strip()
        ):
            raise ValueError("text_model_name must be a non-empty string")

    @staticmethod
    def resolve_path(value: str) -> Path:
        return Path(os.path.expandvars(value)).expanduser()

    @property
    def resolved_annotation_dir(self) -> Path:
        if not self.annotation_dir.strip():
            raise ValueError("COCO annotation_dir must be configured")
        return self.resolve_path(self.annotation_dir)

    def image_dir_for(self, split: str) -> Path:
        if split == "train":
            value = self.train_image_dir
        elif split == "validation":
            value = self.validation_image_dir
        else:
            raise ValueError("split must be 'train' or 'validation'")
        if not value.strip():
            raise ValueError(f"COCO {split}_image_dir must be configured")
        return self.resolve_path(value)


@dataclasses.dataclass
class ModelConfig:
    name: str = "cgan_baseline"
    latent_dim: int = 100
    embedding_dim: int = 256
    num_classes: int = 102


@dataclasses.dataclass
class TrainingConfig:
    epochs: int = 50
    learning_rate: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    seed: int = 42
    checkpoint_dir: str = "experiments"
    log_every_n_steps: int = 50


@dataclasses.dataclass
class TrackingConfig:
    enabled: bool = False  # flip on once we start real training (Task 3+)
    project_name: str = "text-to-image-internship"
    run_name: str | None = None


@dataclasses.dataclass
class InferenceConfig:
    """Config for the pretrained Stable Diffusion baseline (provided project).

    Kept separate from ModelConfig: ModelConfig describes models we train
    ourselves (the CGAN); this describes a pretrained model we only run
    inference on (and later fine-tune in Task 5).
    """

    pretrained_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    default_scheduler: str = "euler_a"
    output_dir: str = "outputs"


@dataclasses.dataclass
class ExperimentConfig:
    """Top-level config: composes the sections above.

    This is what code actually receives — never pass raw dicts into
    training/model code once this exists.
    """

    experiment_name: str = "unnamed_experiment"
    data: DataConfig = dataclasses.field(default_factory=DataConfig)
    model: ModelConfig = dataclasses.field(default_factory=ModelConfig)
    training: TrainingConfig = dataclasses.field(default_factory=TrainingConfig)
    tracking: TrackingConfig = dataclasses.field(default_factory=TrackingConfig)
    inference: InferenceConfig = dataclasses.field(default_factory=InferenceConfig)
    # Append new config sections to preserve the existing positional field order.
    coco: COCODataConfig = dataclasses.field(default_factory=COCODataConfig)


def _build_section(section_cls: type, raw: dict[str, Any] | None) -> Any:
    """Instantiate a dataclass section from a dict, ignoring absent keys."""
    if raw is None:
        return section_cls()
    if not isinstance(raw, dict):
        raise ValueError(f"{section_cls.__name__} config must be a mapping")
    valid_fields = {f.name for f in dataclasses.fields(section_cls)}
    unknown = set(raw) - valid_fields
    if unknown:
        raise ValueError(
            f"Unknown config keys for {section_cls.__name__}: {sorted(unknown)}"
        )
    return section_cls(**raw)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a YAML file into a typed ExperimentConfig.

    Raises:
        FileNotFoundError: if the YAML file does not exist.
        ValueError: if the YAML contains keys that don't map to any
            dataclass field (fail fast instead of silently ignoring typos).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError("Experiment config must contain a YAML mapping")

    return ExperimentConfig(
        experiment_name=raw.get("experiment_name", "unnamed_experiment"),
        data=_build_section(DataConfig, raw.get("data")),
        coco=_build_section(COCODataConfig, raw.get("coco")),
        model=_build_section(ModelConfig, raw.get("model")),
        training=_build_section(TrainingConfig, raw.get("training")),
        tracking=_build_section(TrackingConfig, raw.get("tracking")),
        inference=_build_section(InferenceConfig, raw.get("inference")),
    )
