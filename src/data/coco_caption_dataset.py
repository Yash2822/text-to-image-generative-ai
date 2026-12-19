from __future__ import annotations

from pathlib import Path, PureWindowsPath
from typing import Any, Callable

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from src.data.coco_annotations import COCOAnnotationLoader


ImageTransform = Callable[[Image.Image], torch.Tensor]


class COCOCaptionDataset(Dataset[dict[str, Any]]):
    """A map-style dataset with one sample per COCO image-caption pair.

    COCO has multiple captions per image. This dataset indexes caption
    annotations, not unique images, so every valid caption is exposed once per
    epoch. Images are opened lazily in ``__getitem__``; no decoded image array
    is cached in memory.

    The supplied ``COCOAnnotationLoader`` is reused so annotation parsing and
    indexing remain centralized in the existing data module.
    """

    def __init__(
        self,
        loader: COCOAnnotationLoader,
        image_dir: str | Path,
        transform: ImageTransform,
    ) -> None:
        self.loader = loader
        self.image_dir = Path(image_dir).expanduser()
        if not self.image_dir.is_dir():
            raise FileNotFoundError(
                f"COCO image directory does not exist: {self.image_dir}"
            )
        if not callable(transform):
            raise TypeError("transform must be callable")
        self.transform = transform

        records = loader.captions.get("annotations")
        if not isinstance(records, list):
            raise ValueError("Caption annotations must be a list")
        if not records:
            raise ValueError("COCO caption dataset contains no caption records")

        self._caption_records = records
        for index, record in enumerate(self._caption_records):
            if not isinstance(record, dict):
                raise ValueError(f"Caption record {index} must be an object")
            caption = record.get("caption")
            image_id = record.get("image_id")
            caption_id = record.get("id")
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(
                    f"Caption record at index {index} has an empty or invalid caption"
                )
            if isinstance(image_id, bool) or not isinstance(image_id, int):
                raise ValueError(
                    f"Caption record at index {index} has an invalid image_id"
                )
            if image_id not in loader.images_by_id:
                raise ValueError(
                    f"Caption record {caption_id!r} references unknown image {image_id}"
                )
            if isinstance(caption_id, bool) or not isinstance(caption_id, int):
                raise ValueError(
                    f"Caption record at index {index} has an invalid caption id"
                )

            metadata = loader.get_image(image_id)
            file_name = metadata.get("file_name")
            if not isinstance(file_name, str) or not file_name.strip():
                raise ValueError(
                    f"Image {image_id} has an invalid file_name"
                )
            # COCO image file names are simple names. Reject paths that could
            # escape the configured image directory.
            if (
                Path(file_name).name != file_name
                or PureWindowsPath(file_name).name != file_name
                or "/" in file_name
                or "\\" in file_name
            ):
                raise ValueError(
                    f"Image {image_id} has an unsafe file_name: {file_name!r}"
                )

    def __len__(self) -> int:
        return len(self._caption_records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("dataset index must be an integer")
        if index < 0 or index >= len(self):
            raise IndexError(f"dataset index out of range: {index}")

        record = self._caption_records[index]
        image_id = record["image_id"]
        image_metadata = self.loader.get_image(image_id)
        file_name = image_metadata["file_name"]
        image_path = self.image_dir / file_name

        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
        except (OSError, UnidentifiedImageError) as exc:
            raise RuntimeError(
                "Could not read COCO image "
                f"{file_name!r} for image_id={image_id}, "
                f"caption_id={record['id']}"
            ) from exc

        image_tensor = self.transform(image)
        if not isinstance(image_tensor, torch.Tensor):
            raise TypeError("transform must return a torch.Tensor")
        if image_tensor.ndim != 3 or image_tensor.shape[0] != 3:
            raise ValueError(
                "image transform must return a CHW tensor with 3 channels"
            )

        return {
            "image": image_tensor,
            "caption": record["caption"],
            "image_id": image_id,
            "caption_id": record["id"],
            "file_name": file_name,
        }
