from __future__ import annotations

import importlib
import json
import os
import sys

import pytest
import types
from pathlib import Path

import torch
from PIL import Image


def _install_loader_stub(monkeypatch):
    module = types.ModuleType("src.data.coco_annotations")

    class COCOAnnotationLoader:
        def __init__(self, instances_path, captions_path):
            instances = json.loads(Path(instances_path).read_text(encoding="utf-8"))
            captions = json.loads(Path(captions_path).read_text(encoding="utf-8"))
            self.images_by_id = {row["id"]: row for row in instances["images"]}
            self.captions = captions

        def get_image(self, image_id):
            return self.images_by_id[image_id]

    module.COCOAnnotationLoader = COCOAnnotationLoader
    monkeypatch.setitem(sys.modules, "src.data.coco_annotations", module)
    sys.modules.pop("src.data.coco_lora_dataset", None)
    imported = importlib.import_module("src.data.coco_lora_dataset")
    return imported.COCOCaptionImageDataset


@pytest.fixture
def dataset_class(monkeypatch):
    selected_class = _install_loader_stub(monkeypatch)
    yield selected_class
    # Do not leave the module holding the fake loader in sys.modules for the
    # rest of the repository's test suite.
    sys.modules.pop("src.data.coco_lora_dataset", None)


def _make_dataset_files(root: Path):
    annotation_dir = root / "annotations"
    image_dir = root / "images"
    annotation_dir.mkdir()
    image_dir.mkdir()
    Image.new("RGB", (96, 48), (220, 60, 30)).save(image_dir / "000000000001.jpg")
    instances = {
        "images": [{"id": 1, "file_name": "000000000001.jpg", "width": 96, "height": 48}],
        "categories": [],
        "annotations": [],
    }
    captions = {
        "images": [{"id": 1}],
        "annotations": [
            {"id": 11, "image_id": 1, "caption": "A red car."},
            {"id": 12, "image_id": 1, "caption": "A car parked outside."},
        ],
    }
    (annotation_dir / "instances_train2017.json").write_text(json.dumps(instances), encoding="utf-8")
    (annotation_dir / "captions_train2017.json").write_text(json.dumps(captions), encoding="utf-8")
    return annotation_dir, image_dir


def test_dataset_returns_sd_normalized_rgb_tensor(tmp_path, dataset_class):
    annotation_dir, image_dir = _make_dataset_files(tmp_path)
    dataset = dataset_class(annotation_dir, image_dir, resolution=64, max_samples=10, seed=3)
    item = dataset[0]
    assert item["pixel_values"].shape == (3, 64, 64)
    assert item["pixel_values"].dtype == torch.float32
    assert float(item["pixel_values"].min()) >= -1.0
    assert float(item["pixel_values"].max()) <= 1.0
    assert isinstance(item["caption"], str)


def test_sampling_and_fingerprint_are_deterministic(tmp_path, dataset_class):
    annotation_dir, image_dir = _make_dataset_files(tmp_path)
    one = dataset_class(annotation_dir, image_dir, resolution=64, max_samples=1, seed=9)
    two = dataset_class(annotation_dir, image_dir, resolution=64, max_samples=1, seed=9)
    assert one.samples == two.samples
    assert one.fingerprint == two.fingerprint

    image_path = image_dir / "000000000001.jpg"
    stat = image_path.stat()
    os.utime(image_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    three = dataset_class(annotation_dir, image_dir, resolution=64, max_samples=1, seed=9)
    assert three.fingerprint != one.fingerprint


def test_dataset_rejects_path_traversal(tmp_path, dataset_class):
    annotation_dir, image_dir = _make_dataset_files(tmp_path)
    captions_path = annotation_dir / "captions_train2017.json"
    payload = json.loads(captions_path.read_text(encoding="utf-8"))
    payload["annotations"][0]["caption"] = "Caption"
    # Replace the indexed image filename with a traversal path.
    instances_path = annotation_dir / "instances_train2017.json"
    instances = json.loads(instances_path.read_text(encoding="utf-8"))
    instances["images"][0]["file_name"] = "../outside.jpg"
    instances_path.write_text(json.dumps(instances), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe COCO filename"):
        dataset_class(annotation_dir, image_dir, resolution=64, max_samples=2, seed=1)
