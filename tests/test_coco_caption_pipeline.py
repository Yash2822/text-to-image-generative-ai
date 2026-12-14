from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.data.coco_annotations import COCOAnnotationLoader
from src.data.coco_caption_collate import COCOCaptionCollator
from src.data.coco_caption_dataset import COCOCaptionDataset
from src.data.coco_dataloader import build_coco_dataloader
from src.data.coco_image_transforms import COCOResizePad
from src.utils.config import (
    COCODataConfig,
    DataConfig,
    ExperimentConfig,
    InferenceConfig,
    ModelConfig,
    TrackingConfig,
    TrainingConfig,
    load_config,
)
from src.text.tokenizer import TokenizedText


class FakeTokenizer:
    def tokenize(self, texts: list[str]) -> TokenizedText:
        rows = len(texts)
        input_ids = torch.arange(rows * 5, dtype=torch.long).reshape(rows, 5)
        attention_mask = torch.ones((rows, 5), dtype=torch.long)
        return TokenizedText(input_ids=input_ids, attention_mask=attention_mask)


class BadTokenizer:
    def tokenize(self, texts: list[str]) -> object:
        return object()


@pytest.fixture
def coco_fixture(tmp_path: Path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.new("RGB", (40, 20), (255, 0, 0)).save(image_dir / "000000000001.jpg")
    Image.new("RGB", (20, 40), (0, 255, 0)).save(image_dir / "000000000002.jpg")

    images = [
        {"id": 1, "file_name": "000000000001.jpg", "width": 40, "height": 20},
        {"id": 2, "file_name": "000000000002.jpg", "width": 20, "height": 40},
    ]
    instances = {
        "images": images,
        "categories": [{"id": 1, "name": "object"}],
        "annotations": [],
    }
    captions = {
        "images": images,
        "annotations": [
            {"id": 101, "image_id": 1, "caption": "A red landscape image."},
            {"id": 102, "image_id": 1, "caption": "A second caption."},
            {"id": 103, "image_id": 2, "caption": "A green portrait image."},
        ],
    }
    instances_path = tmp_path / "instances_train2017.json"
    captions_path = tmp_path / "captions_train2017.json"
    instances_path.write_text(json.dumps(instances), encoding="utf-8")
    captions_path.write_text(json.dumps(captions), encoding="utf-8")
    loader = COCOAnnotationLoader(instances_path, captions_path)
    return tmp_path, image_dir, loader


def test_resize_pad_preserves_aspect_ratio_and_returns_chw(coco_fixture) -> None:
    _, image_dir, _ = coco_fixture
    with Image.open(image_dir / "000000000001.jpg") as image:
        tensor = COCOResizePad(32)(image)

    assert tensor.shape == (3, 32, 32)
    assert tensor.dtype == torch.float32
    assert tensor.min() >= 0.0
    assert tensor.max() <= 1.0
    # 40x20 becomes 32x16 with 8px vertical padding on each side.
    assert torch.allclose(tensor[:, :7, :], torch.full_like(tensor[:, :7, :], 127 / 255), atol=1e-6)


def test_resize_pad_supports_minus_one_one() -> None:
    tensor = COCOResizePad(16, image_range="minus_one_one")(
        Image.new("RGB", (16, 16), (255, 0, 127))
    )
    assert tensor.shape == (3, 16, 16)
    assert tensor.min() >= -1.0
    assert tensor.max() <= 1.0


@pytest.mark.parametrize("kwargs", [
    {"image_size": 0},
    {"image_size": True},
    {"image_size": 16, "image_range": "invalid"},
    {"image_size": 16, "fill": 256},
])
def test_resize_pad_rejects_invalid_arguments(kwargs) -> None:
    with pytest.raises((TypeError, ValueError)):
        COCOResizePad(**kwargs)


def test_dataset_has_one_row_per_caption_and_loads_rgb_tensor(coco_fixture) -> None:
    _, image_dir, loader = coco_fixture
    dataset = COCOCaptionDataset(loader, image_dir, COCOResizePad(32))

    assert len(dataset) == 3
    first = dataset[0]
    assert first["image"].shape == (3, 32, 32)
    assert first["image_id"] == 1
    assert first["caption_id"] == 101
    assert first["caption"] == "A red landscape image."
    assert first["file_name"] == "000000000001.jpg"
    assert dataset[1]["image_id"] == 1  # one image can have multiple captions


def test_dataset_rejects_missing_image_directory(coco_fixture, tmp_path) -> None:
    _, _, loader = coco_fixture
    with pytest.raises(FileNotFoundError):
        COCOCaptionDataset(loader, tmp_path / "missing", COCOResizePad(32))


def test_dataset_rejects_out_of_range_and_non_integer_indices(coco_fixture) -> None:
    _, image_dir, loader = coco_fixture
    dataset = COCOCaptionDataset(loader, image_dir, COCOResizePad(32))
    with pytest.raises(IndexError):
        dataset[3]
    with pytest.raises(TypeError):
        dataset[1.5]


def test_dataset_reports_missing_image_with_identifiers(coco_fixture, tmp_path) -> None:
    _, image_dir, loader = coco_fixture
    (image_dir / "000000000001.jpg").unlink()
    dataset = COCOCaptionDataset(loader, image_dir, COCOResizePad(32))
    with pytest.raises(RuntimeError, match="image_id=1, caption_id=101"):
        dataset[0]


def test_dataset_rejects_unsafe_file_name(tmp_path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image = {"id": 1, "file_name": "../outside.jpg", "width": 10, "height": 10}
    instances = {"images": [image], "categories": [], "annotations": []}
    captions = {"images": [image], "annotations": [{"id": 1, "image_id": 1, "caption": "A scene."}]}
    instances_path = tmp_path / "instances.json"
    captions_path = tmp_path / "captions.json"
    instances_path.write_text(json.dumps(instances), encoding="utf-8")
    captions_path.write_text(json.dumps(captions), encoding="utf-8")
    loader = COCOAnnotationLoader(instances_path, captions_path)
    with pytest.raises(ValueError, match="unsafe file_name"):
        COCOCaptionDataset(loader, image_dir, COCOResizePad(16))


def test_collator_stacks_images_and_tokenizes_text(coco_fixture) -> None:
    _, image_dir, loader = coco_fixture
    dataset = COCOCaptionDataset(loader, image_dir, COCOResizePad(16))
    collator = COCOCaptionCollator(FakeTokenizer())
    batch = collator([dataset[0], dataset[2]])

    assert batch["images"].shape == (2, 3, 16, 16)
    assert batch["tokenized_text"].input_ids.shape == (2, 5)
    assert batch["image_ids"].tolist() == [1, 2]
    assert batch["caption_ids"].tolist() == [101, 103]
    assert len(batch["captions"]) == 2


def test_collator_rejects_empty_batch() -> None:
    with pytest.raises(ValueError, match="empty batch"):
        COCOCaptionCollator(FakeTokenizer())([])


def test_collator_rejects_bad_tokenizer_output(coco_fixture) -> None:
    _, image_dir, loader = coco_fixture
    dataset = COCOCaptionDataset(loader, image_dir, COCOResizePad(16))
    collator = COCOCaptionCollator(BadTokenizer())
    with pytest.raises(TypeError, match="TokenizedText"):
        collator([dataset[0]])


def test_coco_config_loads_env_vars_and_rejects_unknown_keys(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COCO_TEST_ROOT", str(tmp_path))
    config_path = tmp_path / "coco.yaml"
    config_path.write_text(
        "experiment_name: test_coco\n"
        "coco:\n"
        "  annotation_dir: '$COCO_TEST_ROOT/ann'\n"
        "  train_image_dir: '$COCO_TEST_ROOT/train'\n"
        "  validation_image_dir: '$COCO_TEST_ROOT/val'\n"
        "  image_size: 32\n  batch_size: 2\n  num_workers: 0\n",
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config.coco.resolved_annotation_dir == tmp_path / "ann"
    assert config.coco.image_dir_for("train") == tmp_path / "train"
    assert config.coco.image_dir_for("validation") == tmp_path / "val"

    config_path.write_text(
        "coco:\n  annotation_dir: ann\n  train_image_dir: train\n"
        "  validation_image_dir: val\n  unknown: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown config keys for COCODataConfig"):
        load_config(config_path)


def test_coco_config_rejects_invalid_batch_and_workers() -> None:
    with pytest.raises(ValueError, match="batch_size must be positive"):
        COCODataConfig("ann", "train", "val", batch_size=0)
    with pytest.raises(ValueError, match="num_workers cannot be negative"):
        COCODataConfig("ann", "train", "val", num_workers=-1)
    with pytest.raises(ValueError, match="text_model_name"):
        COCODataConfig("ann", "train", "val", text_model_name=" ")


def test_existing_experiment_config_without_coco_section_keeps_defaults(tmp_path) -> None:
    config_path = tmp_path / "base_like.yaml"
    config_path.write_text("experiment_name: old_config\n", encoding="utf-8")
    config = load_config(config_path)
    assert config.experiment_name == "old_config"
    assert config.data.dataset_name == "oxford-102-flowers"
    assert config.coco.image_size == 256
    assert config.coco.annotation_dir == ""


def test_experiment_config_preserves_legacy_positional_arguments() -> None:
    data = DataConfig()
    model = ModelConfig()
    training = TrainingConfig()
    tracking = TrackingConfig()
    inference = InferenceConfig()
    config = ExperimentConfig("legacy", data, model, training, tracking, inference)
    assert config.data is data
    assert config.model is model
    assert config.training is training
    assert config.tracking is tracking
    assert config.inference is inference
    assert config.coco.annotation_dir == ""


def test_build_dataloader_produces_batch_from_synthetic_split(coco_fixture, tmp_path) -> None:
    _, image_dir, _ = coco_fixture
    annotation_dir = tmp_path / "ann"
    annotation_dir.mkdir()
    # Reuse the synthetic annotation files under the train split names.
    source_root = tmp_path
    (annotation_dir / "instances_train2017.json").write_text(
        (source_root / "instances_train2017.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (annotation_dir / "captions_train2017.json").write_text(
        (source_root / "captions_train2017.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    config = COCODataConfig(
        annotation_dir=str(annotation_dir),
        train_image_dir=str(image_dir),
        validation_image_dir=str(image_dir),
        image_size=16,
        batch_size=2,
        num_workers=0,
    )
    from src.utils.config import ExperimentConfig
    experiment = ExperimentConfig(coco=config)
    dataloader = build_coco_dataloader(experiment, "train", FakeTokenizer(), seed=17)
    batch = next(iter(dataloader))

    assert batch["images"].shape == (2, 3, 16, 16)
    assert batch["tokenized_text"].input_ids.shape == (2, 5)
    assert len(dataloader.dataset) == 3


def test_build_dataloader_rejects_invalid_split(coco_fixture) -> None:
    _, _, _ = coco_fixture
    config = COCODataConfig("ann", "train", "val")
    with pytest.raises(ValueError, match="split must"):
        build_coco_dataloader(config, "test", FakeTokenizer())


def test_collator_rejects_non_tensor_tokenized_fields(coco_fixture) -> None:
    _, image_dir, loader = coco_fixture
    dataset = COCOCaptionDataset(loader, image_dir, COCOResizePad(16))

    class InvalidTensorTokenizer:
        def tokenize(self, texts: list[str]) -> TokenizedText:
            return TokenizedText(input_ids="bad", attention_mask=torch.ones(1, 5))

    with pytest.raises(TypeError, match="must both be torch tensors"):
        COCOCaptionCollator(InvalidTensorTokenizer())([dataset[0]])


def test_build_dataloader_validation_split_is_sequential(coco_fixture, tmp_path) -> None:
    _, image_dir, _ = coco_fixture
    annotation_dir = tmp_path / "ann"
    annotation_dir.mkdir()
    (annotation_dir / "instances_val2017.json").write_text(
        (tmp_path / "instances_train2017.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (annotation_dir / "captions_val2017.json").write_text(
        (tmp_path / "captions_train2017.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    config = COCODataConfig(
        annotation_dir=str(annotation_dir),
        train_image_dir=str(image_dir),
        validation_image_dir=str(image_dir),
        image_size=16,
        batch_size=2,
        num_workers=0,
    )

    loader = build_coco_dataloader(config, "validation", FakeTokenizer())
    batch = next(iter(loader))
    assert batch["caption_ids"].tolist() == [101, 102]
