from __future__ import annotations

from pathlib import Path
import sys
import types

import pytest
import torch
from torch.utils.data import Dataset

# The loader module only needs the tokenizer type at import time. Keep this
# focused unit test runnable in minimal CPU environments without Transformers.
try:
    import transformers  # noqa: F401
except ImportError:
    transformers_stub = types.ModuleType("transformers")
    transformers_stub.CLIPTokenizer = object  # type: ignore[attr-defined]
    sys.modules["transformers"] = transformers_stub

import src.data.coco_dataloader as coco_dataloader
from src.data.resumable_random_sampler import ResumableRandomSampler


class _FakeConfig:
    batch_size = 2
    num_workers = 0
    pin_memory = False
    image_size = 64
    image_range = "zero_one"

    @property
    def resolved_annotation_dir(self) -> Path:
        return Path(".")

    @staticmethod
    def image_dir_for(split: str) -> Path:
        assert split in ("train", "validation")
        return Path(".")


class _FakeDataset(Dataset[int]):
    def __len__(self) -> int:
        return 11

    def __getitem__(self, index: int) -> int:
        return index


class _FakeAnnotationLoader:
    def __init__(self, **_kwargs: object) -> None:
        pass


class _FakeTransform:
    def __init__(self, **_kwargs: object) -> None:
        pass


def _identity_collator(_tokenizer: object):
    return lambda samples: samples


def test_build_coco_dataloader_accepts_a_resumable_sampler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(coco_dataloader, "COCOAnnotationLoader", _FakeAnnotationLoader)
    monkeypatch.setattr(coco_dataloader, "COCOResizePad", _FakeTransform)
    monkeypatch.setattr(coco_dataloader, "COCOCaptionDataset", lambda **_kwargs: _FakeDataset())
    monkeypatch.setattr(coco_dataloader, "COCOCaptionCollator", _identity_collator)

    loader = coco_dataloader.build_coco_dataloader(
        _FakeConfig(),
        "train",
        tokenizer=object(),
        sampler_factory=lambda dataset: ResumableRandomSampler(dataset, seed=31),
    )

    assert isinstance(loader.sampler, ResumableRandomSampler)
    assert len(loader.dataset) == 11
    flattened = [value for batch in loader for value in batch]
    assert sorted(flattened) == list(range(11))


def test_build_coco_dataloader_rejects_shuffle_with_sampler_factory() -> None:
    with pytest.raises(ValueError, match="shuffle=True"):
        coco_dataloader.build_coco_dataloader(
            _FakeConfig(),
            "train",
            tokenizer=object(),
            shuffle=True,
            sampler_factory=lambda dataset: ResumableRandomSampler(dataset, seed=31),
        )


def test_build_coco_dataloader_rejects_none_sampler_factory_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(coco_dataloader, "COCOAnnotationLoader", _FakeAnnotationLoader)
    monkeypatch.setattr(coco_dataloader, "COCOResizePad", _FakeTransform)
    monkeypatch.setattr(coco_dataloader, "COCOCaptionDataset", lambda **_kwargs: _FakeDataset())
    monkeypatch.setattr(coco_dataloader, "COCOCaptionCollator", _identity_collator)

    with pytest.raises(TypeError, match="not None"):
        coco_dataloader.build_coco_dataloader(
            _FakeConfig(),
            "train",
            tokenizer=object(),
            sampler_factory=lambda _dataset: None,
        )
