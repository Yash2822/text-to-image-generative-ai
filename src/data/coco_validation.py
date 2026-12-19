from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any

from src.data.coco_annotations import COCOAnnotationLoader


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors


class COCOValidator:
    """Performs integrity checks on a loaded COCO dataset."""

    def __init__(
        self,
        loader: COCOAnnotationLoader,
        image_dir: str | Path,
    ) -> None:
        self.loader = loader
        self.image_dir = Path(image_dir)

    @staticmethod
    def _is_finite_number(value: Any) -> bool:
        return (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )

    def validate(self) -> ValidationReport:
        report = ValidationReport()

        self._validate_image_directory(report)
        self._validate_unique_ids(report)
        self._validate_image_files(report)
        self._validate_annotation_references(report)
        self._validate_category_references(report)
        self._validate_caption_references(report)
        self._validate_image_dimensions(report)
        self._validate_bounding_boxes(report)
        self._validate_captions(report)

        return report

    def _validate_image_directory(self, report: ValidationReport) -> None:
        if not self.image_dir.exists():
            report.errors.append(
                f"Image directory does not exist: {self.image_dir}"
            )
        elif not self.image_dir.is_dir():
            report.errors.append(
                f"Image path is not a directory: {self.image_dir}"
            )

    def _validate_unique_ids(self, report: ValidationReport) -> None:
        id_groups = (
            (
                "image",
                [image["id"] for image in self.loader.instances["images"]],
            ),
            (
                "object annotation",
                [
                    annotation["id"]
                    for annotation in self.loader.instances["annotations"]
                ],
            ),
            (
                "caption",
                [
                    annotation["id"]
                    for annotation in self.loader.captions["annotations"]
                ],
            ),
        )

        for label, ids in id_groups:
            try:
                duplicate = len(ids) != len(set(ids))
            except TypeError:
                report.errors.append(
                    f"Invalid {label} IDs: IDs must be hashable scalar values"
                )
                continue

            if duplicate:
                if label == "object annotation":
                    report.errors.append(
                        "Duplicate object annotation IDs detected"
                    )
                else:
                    report.errors.append(f"Duplicate {label} IDs detected")

    def _validate_image_files(self, report: ValidationReport) -> None:
        if not self.image_dir.is_dir():
            return

        missing = []
        for image in self.loader.instances["images"]:
            file_name = image.get("file_name")
            if not isinstance(file_name, str) or not file_name:
                missing.append(str(file_name))
                continue

            path = self.image_dir / file_name
            if not path.is_file():
                missing.append(file_name)

        if missing:
            report.errors.append(
                f"{len(missing)} image files are missing"
            )

    def _validate_annotation_references(self, report: ValidationReport) -> None:
        valid_image_ids = set(self.loader.images_by_id)
        invalid = [
            annotation["id"]
            for annotation in self.loader.instances["annotations"]
            if annotation["image_id"] not in valid_image_ids
        ]

        if invalid:
            report.errors.append(
                f"{len(invalid)} object annotations reference unknown images"
            )

    def _validate_category_references(self, report: ValidationReport) -> None:
        valid_category_ids = set(self.loader.categories_by_id)
        invalid = [
            annotation["id"]
            for annotation in self.loader.instances["annotations"]
            if annotation["category_id"] not in valid_category_ids
        ]

        if invalid:
            report.errors.append(
                f"{len(invalid)} annotations reference unknown categories"
            )

    def _validate_caption_references(self, report: ValidationReport) -> None:
        valid_image_ids = set(self.loader.images_by_id)
        invalid = [
            annotation["id"]
            for annotation in self.loader.captions["annotations"]
            if annotation["image_id"] not in valid_image_ids
        ]

        if invalid:
            report.errors.append(
                f"{len(invalid)} captions reference unknown images"
            )

    def _validate_image_dimensions(self, report: ValidationReport) -> None:
        invalid = [
            image["id"]
            for image in self.loader.instances["images"]
            if not self._is_finite_number(image.get("width"))
            or not self._is_finite_number(image.get("height"))
            or image["width"] <= 0
            or image["height"] <= 0
        ]

        if invalid:
            report.errors.append(
                f"{len(invalid)} images have invalid dimensions"
            )

    def _validate_bounding_boxes(self, report: ValidationReport) -> None:
        invalid = 0

        for annotation in self.loader.instances["annotations"]:
            bbox = annotation.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                invalid += 1
                continue

            x, y, width, height = bbox
            if not all(
                self._is_finite_number(value)
                for value in (x, y, width, height)
            ):
                invalid += 1
                continue

            if x < 0 or y < 0 or width <= 0 or height <= 0:
                invalid += 1
                continue

            image = self.loader.images_by_id.get(annotation["image_id"])
            if image is None:
                # The image-reference check reports this independently.
                continue

            image_width = image.get("width")
            image_height = image.get("height")
            if not self._is_finite_number(image_width) or not self._is_finite_number(image_height):
                # The dimension check reports invalid image metadata.
                continue

            if x + width > image_width or y + height > image_height:
                invalid += 1

        if invalid:
            report.errors.append(
                f"{invalid} annotations have invalid bounding boxes"
            )

    def _validate_captions(self, report: ValidationReport) -> None:
        empty = [
            annotation["id"]
            for annotation in self.loader.captions["annotations"]
            if not isinstance(annotation.get("caption"), str)
            or not annotation["caption"].strip()
        ]

        if empty:
            report.errors.append(f"{len(empty)} empty captions detected")

        images_without_captions = [
            image_id
            for image_id in self.loader.images_by_id
            if not self.loader.get_captions(image_id)
        ]

        if images_without_captions:
            report.warnings.append(
                f"{len(images_without_captions)} images have no captions"
            )
