from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from src.data.coco_annotations import COCOAnnotationLoader
from src.data.coco_statistics import COCOStatistics
from src.data.coco_validation import COCOValidator
from src.data.coco_visualization import COCOVisualizer


IMAGE_RECORDS = [
    {"id": 1, "file_name": "000000000001.jpg", "width": 640, "height": 480},
    {"id": 2, "file_name": "000000000002.jpg", "width": 480, "height": 640},
]
CATEGORY_RECORDS = [
    {"id": 1, "name": "person"},
    {"id": 2, "name": "car"},
]
ANNOTATION_RECORDS = [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 100, 120]},
    {"id": 2, "image_id": 1, "category_id": 2, "bbox": [200, 50, 80, 90]},
]
CAPTION_RECORDS = [
    {"id": 101, "image_id": 1, "caption": "A person rides a bicycle."},
    {"id": 102, "image_id": 1, "caption": "A red bicycle."},
    {"id": 103, "image_id": 2, "caption": "Two parked cars."},
]


def make_loader(
    tmp_path: Path,
    *,
    instance_images: list[dict] | None = None,
    categories: list[dict] | None = None,
    annotations: list[dict] | None = None,
    caption_images: list[dict] | None = None,
    caption_annotations: list[dict] | None = None,
    create_image_files: bool = False,
) -> tuple[COCOAnnotationLoader, Path]:
    images = [dict(item) for item in (instance_images if instance_images is not None else IMAGE_RECORDS)]
    caption_image_records = [
        dict(item)
        for item in (caption_images if caption_images is not None else images)
    ]

    instances = {
        "images": images,
        "categories": [dict(item) for item in (categories if categories is not None else CATEGORY_RECORDS)],
        "annotations": [dict(item) for item in (annotations if annotations is not None else ANNOTATION_RECORDS)],
    }
    captions = {
        "images": caption_image_records,
        "annotations": [
            dict(item)
            for item in (
                caption_annotations
                if caption_annotations is not None
                else CAPTION_RECORDS
            )
        ],
    }

    instances_path = tmp_path / "instances.json"
    captions_path = tmp_path / "captions.json"
    instances_path.write_text(json.dumps(instances), encoding="utf-8")
    captions_path.write_text(json.dumps(captions), encoding="utf-8")

    image_dir = tmp_path / "images"
    image_dir.mkdir(exist_ok=True)
    if create_image_files:
        for image in images:
            (image_dir / image["file_name"]).touch()

    return COCOAnnotationLoader(instances_path, captions_path), image_dir


# ---------------------------------------------------------------------------
# Annotation loader
# ---------------------------------------------------------------------------


def test_loader_builds_indexes_and_reports_dataset_counts(tmp_path: Path) -> None:
    loader, _ = make_loader(tmp_path)

    assert loader.num_images == 2
    assert loader.num_categories == 2
    assert loader.num_annotations == 2
    assert loader.num_captions == 3
    assert loader.get_image(1)["file_name"] == "000000000001.jpg"
    assert loader.get_category_name(2) == "car"
    assert len(loader.get_annotations(1)) == 2
    assert loader.get_annotations(2) == []
    assert len(loader.get_captions(1)) == 2
    assert loader.get_captions(2) == ["Two parked cars."]


def test_loader_rejects_missing_annotation_file(tmp_path: Path) -> None:
    instances_path = tmp_path / "instances.json"
    instances_path.write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="captions.json"):
        COCOAnnotationLoader(instances_path, tmp_path / "captions.json")


def test_loader_rejects_non_json_path(tmp_path: Path) -> None:
    instances_path = tmp_path / "instances.txt"
    captions_path = tmp_path / "captions.json"
    instances_path.write_text("{}", encoding="utf-8")
    captions_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON"):
        COCOAnnotationLoader(instances_path, captions_path)


def test_loader_rejects_different_instance_and_caption_image_sets(tmp_path: Path) -> None:
    captions_images = [dict(IMAGE_RECORDS[0])]

    with pytest.raises(ValueError, match="different image sets"):
        make_loader(tmp_path, caption_images=captions_images)


def test_loader_rejects_duplicate_image_ids_before_indexing(tmp_path: Path) -> None:
    duplicate_images = [dict(IMAGE_RECORDS[0]), dict(IMAGE_RECORDS[0])]

    with pytest.raises(ValueError, match="Duplicate image IDs"):
        make_loader(
            tmp_path,
            instance_images=duplicate_images,
            caption_images=duplicate_images,
        )


def test_loader_rejects_duplicate_category_ids_before_indexing(tmp_path: Path) -> None:
    duplicate_categories = [dict(CATEGORY_RECORDS[0]), dict(CATEGORY_RECORDS[0])]

    with pytest.raises(ValueError, match="Duplicate category IDs"):
        make_loader(tmp_path, categories=duplicate_categories)


def test_loader_rejects_unknown_image_and_category_lookups(tmp_path: Path) -> None:
    loader, _ = make_loader(tmp_path)

    with pytest.raises(KeyError, match="Unknown COCO image ID"):
        loader.get_image(999)

    with pytest.raises(KeyError, match="Unknown COCO category ID"):
        loader.get_category_name(999)


# ---------------------------------------------------------------------------
# Dataset validator
# ---------------------------------------------------------------------------


def test_validator_accepts_valid_synthetic_dataset(tmp_path: Path) -> None:
    loader, image_dir = make_loader(tmp_path, create_image_files=True)

    report = COCOValidator(loader, image_dir).validate()

    assert report.is_valid
    assert report.errors == []
    assert report.warnings == []


def test_validator_reports_missing_image_files(tmp_path: Path) -> None:
    loader, image_dir = make_loader(tmp_path, create_image_files=False)

    report = COCOValidator(loader, image_dir).validate()

    assert not report.is_valid
    assert any("image files are missing" in error for error in report.errors)


def test_validator_reports_unknown_annotation_image_reference(tmp_path: Path) -> None:
    annotations = [dict(ANNOTATION_RECORDS[0], image_id=999)]
    loader, image_dir = make_loader(
        tmp_path,
        annotations=annotations,
        create_image_files=True,
    )

    report = COCOValidator(loader, image_dir).validate()

    assert any("unknown images" in error for error in report.errors)


def test_validator_reports_unknown_category_reference(tmp_path: Path) -> None:
    annotations = [dict(ANNOTATION_RECORDS[0], category_id=999)]
    loader, image_dir = make_loader(
        tmp_path,
        annotations=annotations,
        create_image_files=True,
    )

    report = COCOValidator(loader, image_dir).validate()

    assert any("unknown categories" in error for error in report.errors)


def test_validator_reports_invalid_image_dimensions(tmp_path: Path) -> None:
    images = [dict(IMAGE_RECORDS[0], width=0), dict(IMAGE_RECORDS[1])]
    loader, image_dir = make_loader(
        tmp_path,
        instance_images=images,
        caption_images=images,
        create_image_files=True,
    )

    report = COCOValidator(loader, image_dir).validate()

    assert any("invalid dimensions" in error for error in report.errors)


@pytest.mark.parametrize(
    "bbox",
    [
        [10, 20, 0, 30],
        [10, 20, 30],
        [-1, 20, 30, 40],
        [630, 20, 30, 40],
        [10, 20, float("nan"), 40],
    ],
)
def test_validator_reports_invalid_bounding_boxes(
    tmp_path: Path,
    bbox: list[float],
) -> None:
    annotations = [dict(ANNOTATION_RECORDS[0], bbox=bbox)]
    loader, image_dir = make_loader(
        tmp_path,
        annotations=annotations,
        create_image_files=True,
    )

    report = COCOValidator(loader, image_dir).validate()

    assert any("invalid bounding boxes" in error for error in report.errors)


def test_validator_reports_empty_captions_and_warns_about_missing_captions(
    tmp_path: Path,
) -> None:
    captions = [dict(CAPTION_RECORDS[0], caption="")]
    loader, image_dir = make_loader(
        tmp_path,
        caption_annotations=captions,
        create_image_files=True,
    )

    report = COCOValidator(loader, image_dir).validate()

    assert any("empty captions" in error for error in report.errors)
    assert any("images have no captions" in warning for warning in report.warnings)


def test_validator_reports_duplicate_ids(tmp_path: Path) -> None:
    annotations = [
        dict(ANNOTATION_RECORDS[0]),
        dict(ANNOTATION_RECORDS[1], id=ANNOTATION_RECORDS[0]["id"]),
    ]
    loader, image_dir = make_loader(
        tmp_path,
        annotations=annotations,
        create_image_files=True,
    )

    report = COCOValidator(loader, image_dir).validate()

    assert any("Duplicate object annotation IDs" in error for error in report.errors)


# ---------------------------------------------------------------------------
# Dataset statistics
# ---------------------------------------------------------------------------


def test_statistics_dataset_and_category_summary(tmp_path: Path) -> None:
    loader, _ = make_loader(tmp_path)
    statistics = COCOStatistics(loader)

    assert statistics.dataset_summary() == {
        "images": 2,
        "categories": 2,
        "annotations": 2,
        "captions": 3,
    }
    assert statistics.category_frequencies() == {"person": 1, "car": 1}
    assert statistics.least_common_categories(1) == [("person", 1)]
    assert statistics.category_imbalance_ratio() == 1.0
    assert statistics.images_without_objects() == 1


def test_statistics_image_and_caption_summaries(tmp_path: Path) -> None:
    loader, _ = make_loader(tmp_path)
    statistics = COCOStatistics(loader)

    object_summary = statistics.objects_per_image()
    assert object_summary.mean == pytest.approx(1.0)
    assert object_summary.median == pytest.approx(1.0)
    assert object_summary.minimum == 0.0
    assert object_summary.maximum == 2.0
    assert object_summary.std == pytest.approx(1.0)

    caption_summary = statistics.captions_per_image()
    assert caption_summary.mean == pytest.approx(1.5)
    assert caption_summary.minimum == 1.0
    assert caption_summary.maximum == 2.0

    word_summary = statistics.caption_word_lengths()
    assert word_summary.mean == pytest.approx(11 / 3)


def test_statistics_image_dimensions_area_aspect_and_orientation(tmp_path: Path) -> None:
    loader, _ = make_loader(tmp_path)
    statistics = COCOStatistics(loader)

    assert statistics.image_widths().mean == pytest.approx(560.0)
    assert statistics.image_heights().mean == pytest.approx(560.0)
    assert statistics.image_areas().minimum == pytest.approx(640 * 480)
    assert statistics.image_areas().maximum == pytest.approx(640 * 480)
    assert statistics.aspect_ratios().mean == pytest.approx((4 / 3 + 3 / 4) / 2)
    assert statistics.orientation_counts() == {"landscape": 1, "portrait": 1}


def test_statistics_rejects_negative_category_limit(tmp_path: Path) -> None:
    loader, _ = make_loader(tmp_path)
    statistics = COCOStatistics(loader)

    with pytest.raises(ValueError, match="non-negative"):
        statistics.least_common_categories(-1)


def test_statistics_handles_dataset_without_object_annotations(tmp_path: Path) -> None:
    loader, _ = make_loader(tmp_path, annotations=[])
    statistics = COCOStatistics(loader)

    with pytest.raises(ValueError, match="no object annotations"):
        statistics.category_imbalance_ratio()


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def test_visualizer_writes_all_expected_plots_and_closes_figures(
    tmp_path: Path,
) -> None:
    loader, _ = make_loader(tmp_path)
    output_dir = tmp_path / "plots"
    visualizer = COCOVisualizer(loader, output_dir)
    figures_before = set(plt.get_fignums())

    output_paths = [
        visualizer.plot_category_distribution(),
        visualizer.plot_objects_per_image(),
        visualizer.plot_caption_lengths(),
        visualizer.plot_aspect_ratios(),
        visualizer.plot_orientation_distribution(),
    ]

    assert {path.name for path in output_paths} == {
        "category_distribution.png",
        "objects_per_image.png",
        "caption_lengths.png",
        "aspect_ratios.png",
        "orientation_distribution.png",
    }
    assert all(path.is_file() and path.stat().st_size > 0 for path in output_paths)
    assert set(plt.get_fignums()) == figures_before
