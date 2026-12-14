from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.data.coco_sampling import COCOSampler, SampledImage


@dataclass
class FakeCOCOLoader:
    """Minimal loader double for exercising COCO sample selection."""

    images_by_id: dict[int, dict[str, int]]
    annotations_by_image: dict[int, list[dict[str, int]]]
    captions_by_image: dict[int, list[str]]

    def get_annotations(self, image_id: int) -> list[dict[str, int]]:
        return self.annotations_by_image.get(image_id, [])

    def get_captions(self, image_id: int) -> list[str]:
        return self.captions_by_image.get(image_id, [])


def make_loader(records: list[dict]) -> FakeCOCOLoader:
    images_by_id = {
        record["id"]: {
            "id": record["id"],
            "width": record.get("width", 640),
            "height": record.get("height", 480),
        }
        for record in records
    }
    annotations_by_image = {
        record["id"]: [
            {"id": annotation_id}
            for annotation_id in range(record.get("objects", 0))
        ]
        for record in records
    }
    captions_by_image = {
        record["id"]: list(record.get("captions", []))
        for record in records
    }
    return FakeCOCOLoader(
        images_by_id=images_by_id,
        annotations_by_image=annotations_by_image,
        captions_by_image=captions_by_image,
    )


def test_simplest_image_ignores_zero_object_images_and_breaks_ties_by_id() -> None:
    loader = make_loader([
        {"id": 30, "objects": 0},
        {"id": 20, "objects": 2},
        {"id": 10, "objects": 2},
        {"id": 40, "objects": 5},
    ])

    sample = COCOSampler(loader).simplest_image()

    assert sample == SampledImage(
        image_id=10,
        reason="Simple scene with few annotated objects",
    )


def test_simplest_image_rejects_dataset_without_object_annotations() -> None:
    loader = make_loader([
        {"id": 1, "objects": 0, "captions": ["A scene."]},
        {"id": 2, "objects": 0, "captions": ["Another scene."]},
    ])

    with pytest.raises(ValueError, match="no images with object annotations"):
        COCOSampler(loader).simplest_image()


def test_most_complex_image_selects_highest_object_count_deterministically() -> None:
    loader = make_loader([
        {"id": 30, "objects": 8},
        {"id": 20, "objects": 12},
        {"id": 10, "objects": 12},
    ])

    sample = COCOSampler(loader).most_complex_image()

    assert sample.image_id == 10
    assert sample.reason == "Complex scene with many annotated objects"


def test_most_complex_image_rejects_empty_dataset() -> None:
    loader = make_loader([])

    with pytest.raises(ValueError, match="dataset contains no images"):
        COCOSampler(loader).most_complex_image()


def test_zero_object_image_requires_at_least_one_nonempty_caption() -> None:
    loader = make_loader([
        {"id": 1, "objects": 0, "captions": []},
        {"id": 2, "objects": 0, "captions": ["  ", "A person outdoors."]},
        {"id": 3, "objects": 1, "captions": ["An annotated person."]},
    ])

    sample = COCOSampler(loader).zero_object_image()

    assert sample.image_id == 2
    assert sample.reason == "Image with captions but no object annotations"


def test_zero_object_image_rejects_when_no_captioned_zero_object_exists() -> None:
    loader = make_loader([
        {"id": 1, "objects": 0, "captions": []},
        {"id": 2, "objects": 1, "captions": ["An annotated image."]},
    ])

    with pytest.raises(
        ValueError,
        match="no images with captions and no object annotations",
    ):
        COCOSampler(loader).zero_object_image()


def test_portrait_image_selects_strongest_portrait_orientation() -> None:
    loader = make_loader([
        {"id": 1, "width": 600, "height": 800},
        {"id": 2, "width": 300, "height": 700},
        {"id": 3, "width": 640, "height": 480},
    ])

    sample = COCOSampler(loader).portrait_image()

    assert sample.image_id == 2
    assert sample.reason == "Strong portrait-oriented example"


def test_landscape_image_selects_strongest_landscape_orientation() -> None:
    loader = make_loader([
        {"id": 1, "width": 800, "height": 500},
        {"id": 2, "width": 1200, "height": 500},
        {"id": 3, "width": 640, "height": 480},
    ])

    sample = COCOSampler(loader).landscape_image()

    assert sample.image_id == 2
    assert sample.reason == "Strong landscape-oriented example"


@pytest.mark.parametrize(
    ("method_name", "message"),
    [
        ("portrait_image", "No portrait images found"),
        ("landscape_image", "No landscape images found"),
    ],
)
def test_orientation_methods_reject_invalid_or_nonmatching_dimensions(
    method_name: str,
    message: str,
) -> None:
    loader = make_loader([
        {"id": 1, "width": 640, "height": 0},
        {"id": 2, "width": 640, "height": 480},
    ])

    with pytest.raises(ValueError, match=message):
        getattr(COCOSampler(loader), method_name)()


def test_representative_samples_returns_expected_five_sample_types() -> None:
    loader = make_loader([
        {"id": 101, "objects": 2, "width": 300, "height": 800},
        {"id": 102, "objects": 10, "width": 1500, "height": 500},
        {"id": 103, "objects": 0, "captions": ["A captioned scene."]},
        {"id": 104, "objects": 1, "width": 640, "height": 640},
        {"id": 105, "objects": 15, "width": 640, "height": 640},
    ])

    samples = COCOSampler(loader).representative_samples()

    assert [sample.image_id for sample in samples] == [104, 105, 103, 101, 102]
    assert len({sample.image_id for sample in samples}) == 5
    assert len({sample.reason for sample in samples}) == 5
