from __future__ import annotations

import gc
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from src.data.coco_annotations import COCOAnnotationLoader


class COCOCaptionImageDataset(Dataset):
    """One COCO image-caption pair per row, prepared for Stable Diffusion.

    Images are center-cropped to a square, converted to RGB, and normalized
    to [-1, 1], which is the input range expected by the Stable Diffusion VAE.
    Multiple captions for the same COCO image remain separate training rows.
    """

    def __init__(
        self,
        annotation_dir: str | Path,
        image_dir: str | Path,
        resolution: int = 256,
        max_samples: int = 5000,
        seed: int = 42,
    ) -> None:
        self.annotation_dir = Path(annotation_dir).expanduser().resolve()
        self.image_dir = Path(image_dir).expanduser().resolve()
        self.resolution = int(resolution)
        self.max_samples = int(max_samples)
        self.seed = int(seed)

        if self.resolution < 64 or self.resolution % 8 != 0:
            raise ValueError("resolution must be >= 64 and divisible by 8")
        if self.max_samples <= 0:
            raise ValueError("max_samples must be positive")
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"COCO image directory not found: {self.image_dir}")

        instances_path = self.annotation_dir / "instances_train2017.json"
        captions_path = self.annotation_dir / "captions_train2017.json"
        self.loader = COCOAnnotationLoader(instances_path, captions_path)

        caption_annotations = self.loader.captions.get("annotations", [])
        valid_indices: list[int] = []
        for index, annotation in enumerate(caption_annotations):
            try:
                image_id = int(annotation["image_id"])
            except (KeyError, TypeError, ValueError):
                continue
            caption = annotation.get("caption")
            if image_id in self.loader.images_by_id and isinstance(caption, str) and caption.strip():
                valid_indices.append(index)

        if not valid_indices:
            raise ValueError("No valid COCO image-caption pairs were found")

        # Sample annotation indices before materializing row dictionaries. The
        # raw COCO caption JSON is already loaded by the shared audited loader;
        # avoiding a second 590k-row list keeps peak host RAM lower.
        rng = random.Random(self.seed)
        if len(valid_indices) > self.max_samples:
            selected_indices = rng.sample(valid_indices, self.max_samples)
        else:
            selected_indices = valid_indices

        self.samples: list[dict[str, Any]] = []
        for index in selected_indices:
            annotation = caption_annotations[index]
            image_id = int(annotation["image_id"])
            image_record = self.loader.get_image(image_id)
            self.samples.append(
                {
                    "caption_id": int(annotation.get("id", index)),
                    "image_id": image_id,
                    "file_name": str(image_record["file_name"]),
                    "caption": annotation["caption"].strip(),
                }
            )

        # Release the full COCO annotation structures after the bounded sample
        # has been materialized.
        del caption_annotations, valid_indices, selected_indices
        del self.loader
        gc.collect()

        self.fingerprint = self._compute_fingerprint()

    def _compute_fingerprint(self) -> str:
        sample_fingerprints = []
        for sample in self.samples:
            image_path = self._resolve_image_path(sample["file_name"])
            stat = image_path.stat()
            sample_fingerprints.append(
                (
                    sample["caption_id"],
                    sample["image_id"],
                    sample["file_name"],
                    sample["caption"],
                    stat.st_size,
                    stat.st_mtime_ns,
                )
            )
        payload = {
            "annotation_dir": str(self.annotation_dir),
            "image_dir": str(self.image_dir),
            "resolution": self.resolution,
            "seed": self.seed,
            "samples": sample_fingerprints,
        }
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_image_path(self, file_name: str) -> Path:
        candidate = Path(file_name)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(f"Unsafe COCO filename in annotation: {file_name!r}")
        path = (self.image_dir / candidate).resolve()
        try:
            path.relative_to(self.image_dir)
        except ValueError as exc:
            raise ValueError(f"Image path escapes COCO image directory: {file_name!r}") from exc
        if not path.is_file():
            raise FileNotFoundError(f"COCO image not found: {path}")
        return path

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        image_path = self._resolve_image_path(sample["file_name"])

        try:
            with Image.open(image_path) as source:
                image = ImageOps.fit(
                    source.convert("RGB"),
                    (self.resolution, self.resolution),
                    method=Image.Resampling.BICUBIC,
                    centering=(0.5, 0.5),
                )
                array = np.asarray(image, dtype=np.uint8).copy()
        except Exception as exc:
            raise RuntimeError(f"Could not decode COCO image {image_path}: {exc}") from exc

        pixels = torch.from_numpy(array).permute(2, 0, 1).contiguous().float().div_(127.5).sub_(1.0)
        return {
            "pixel_values": pixels,
            "caption": sample["caption"],
            "image_id": sample["image_id"],
            "caption_id": sample["caption_id"],
        }
