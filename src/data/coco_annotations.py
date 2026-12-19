from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


class COCOAnnotationLoader:
    """Loads and indexes COCO instance and caption annotations."""

    def __init__(
        self,
        instances_path: str | Path,
        captions_path: str | Path,
    ) -> None:
        self.instances_path = Path(instances_path)
        self.captions_path = Path(captions_path)

        self._validate_paths()

        self.instances = self._load_json(self.instances_path)
        self.captions = self._load_json(self.captions_path)
        self._validate_structure()
        self._validate_unique_index_ids()

        self.images_by_id = self._build_image_index()
        self.categories_by_id = self._build_category_index()
        self.annotations_by_image = self._build_annotation_index()
        self.captions_by_image = self._build_caption_index()

        self._validate_dataset()

    def _validate_paths(self) -> None:
        for path in (self.instances_path, self.captions_path):
            if not path.exists():
                raise FileNotFoundError(
                    f"COCO annotation file not found: {path}"
                )

            if not path.is_file():
                raise ValueError(f"Expected an annotation file, got: {path}")

            if path.suffix.lower() != ".json":
                raise ValueError(
                    f"Expected a JSON annotation file, got: {path}"
                )

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        try:
            with path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in COCO annotation file {path}: {exc.msg}"
            ) from exc

        if not isinstance(payload, dict):
            raise ValueError(
                f"COCO annotation file must contain a JSON object: {path}"
            )

        return payload

    @staticmethod
    def _require_records(
        payload: dict[str, Any],
        key: str,
        required_fields: tuple[str, ...],
        source_name: str,
    ) -> list[dict[str, Any]]:
        records = payload.get(key)
        if not isinstance(records, list):
            raise ValueError(
                f"{source_name} must contain a list named '{key}'"
            )

        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(
                    f"{source_name} '{key}' record {index} must be an object"
                )
            missing = [field for field in required_fields if field not in record]
            if missing:
                raise ValueError(
                    f"{source_name} '{key}' record {index} is missing "
                    f"required fields: {', '.join(missing)}"
                )

        return records

    def _validate_structure(self) -> None:
        self._require_records(
            self.instances,
            "images",
            ("id", "file_name", "width", "height"),
            "Instance annotations",
        )
        self._require_records(
            self.instances,
            "categories",
            ("id", "name"),
            "Instance annotations",
        )
        self._require_records(
            self.instances,
            "annotations",
            ("id", "image_id", "category_id", "bbox"),
            "Instance annotations",
        )
        self._require_records(
            self.captions,
            "images",
            ("id",),
            "Caption annotations",
        )
        self._require_records(
            self.captions,
            "annotations",
            ("id", "image_id", "caption"),
            "Caption annotations",
        )

    @staticmethod
    def _reject_duplicate_ids(
        records: list[dict[str, Any]],
        record_name: str,
    ) -> None:
        ids = [record["id"] for record in records]
        try:
            has_duplicates = len(ids) != len(set(ids))
        except TypeError as exc:
            raise ValueError(
                f"{record_name} IDs must be hashable scalar values"
            ) from exc

        if has_duplicates:
            raise ValueError(f"Duplicate {record_name} IDs detected")

    def _validate_unique_index_ids(self) -> None:
        # These records are converted to dictionaries. Duplicate IDs must be
        # rejected before indexing, otherwise earlier records are overwritten.
        self._reject_duplicate_ids(self.instances["images"], "image")
        self._reject_duplicate_ids(self.instances["categories"], "category")

    def _build_image_index(self) -> dict[int, dict[str, Any]]:
        return {
            image["id"]: image
            for image in self.instances["images"]
        }

    def _build_category_index(self) -> dict[int, str]:
        return {
            category["id"]: category["name"]
            for category in self.instances["categories"]
        }

    def _build_annotation_index(self) -> dict[int, list[dict[str, Any]]]:
        index: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)

        for annotation in self.instances["annotations"]:
            index[annotation["image_id"]].append(annotation)

        return dict(index)

    def _build_caption_index(self) -> dict[int, list[str]]:
        index: defaultdict[int, list[str]] = defaultdict(list)

        for annotation in self.captions["annotations"]:
            index[annotation["image_id"]].append(annotation["caption"])

        return dict(index)

    def _validate_dataset(self) -> None:
        instance_image_ids = set(self.images_by_id)
        caption_image_ids = {
            image["id"] for image in self.captions["images"]
        }

        if instance_image_ids != caption_image_ids:
            raise ValueError(
                "Instance and caption files reference different image sets"
            )

    @property
    def num_images(self) -> int:
        return len(self.images_by_id)

    @property
    def num_categories(self) -> int:
        return len(self.categories_by_id)

    @property
    def num_annotations(self) -> int:
        return len(self.instances["annotations"])

    @property
    def num_captions(self) -> int:
        return len(self.captions["annotations"])

    def get_image(self, image_id: int) -> dict[str, Any]:
        if image_id not in self.images_by_id:
            raise KeyError(f"Unknown COCO image ID: {image_id}")
        return self.images_by_id[image_id]

    def get_captions(self, image_id: int) -> list[str]:
        return self.captions_by_image.get(image_id, [])

    def get_annotations(self, image_id: int) -> list[dict[str, Any]]:
        return self.annotations_by_image.get(image_id, [])

    def get_category_name(self, category_id: int) -> str:
        if category_id not in self.categories_by_id:
            raise KeyError(f"Unknown COCO category ID: {category_id}")
        return self.categories_by_id[category_id]
