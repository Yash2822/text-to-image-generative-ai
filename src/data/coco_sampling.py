from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

from src.data.coco_annotations import COCOAnnotationLoader


@dataclass(frozen=True)
class SampledImage:
    """An image selected for qualitative dataset inspection."""

    image_id: int
    reason: str


class COCOSampler:
    """Select deterministic, representative COCO images for inspection.

    Run the COCO validator before sampling so the image metadata and annotation
    references are known to be structurally valid.
    """

    def __init__(self, loader: COCOAnnotationLoader) -> None:
        self.loader = loader

    def _object_count(self, image_id: int) -> int:
        return len(self.loader.get_annotations(image_id))

    def _valid_aspect_ratio(self, image: dict) -> float | None:
        width = image.get("width")
        height = image.get("height")

        valid_width = (
            isinstance(width, Real)
            and not isinstance(width, bool)
            and math.isfinite(float(width))
            and width > 0
        )
        valid_height = (
            isinstance(height, Real)
            and not isinstance(height, bool)
            and math.isfinite(float(height))
            and height > 0
        )
        if not valid_width or not valid_height:
            return None

        return float(width) / float(height)

    def simplest_image(self) -> SampledImage:
        """Return the image with the fewest positive object annotations."""
        candidates = [
            image_id
            for image_id in self.loader.images_by_id
            if self._object_count(image_id) > 0
        ]
        if not candidates:
            raise ValueError(
                "Cannot select a simplest image: "
                "no images with object annotations"
            )

        image_id = min(
            candidates,
            key=lambda candidate_id: (
                self._object_count(candidate_id),
                candidate_id,
            ),
        )
        return SampledImage(
            image_id=image_id,
            reason="Simple scene with few annotated objects",
        )

    def most_complex_image(self) -> SampledImage:
        """Return the image with the greatest number of object annotations."""
        if not self.loader.images_by_id:
            raise ValueError(
                "Cannot select a most complex image: dataset contains no images"
            )

        image_id = min(
            self.loader.images_by_id,
            key=lambda candidate_id: (
                -self._object_count(candidate_id),
                candidate_id,
            ),
        )
        return SampledImage(
            image_id=image_id,
            reason="Complex scene with many annotated objects",
        )

    def zero_object_image(self) -> SampledImage:
        """Return an image with at least one caption and no object annotations."""
        for image_id in sorted(self.loader.images_by_id):
            has_caption = any(
                isinstance(caption, str) and caption.strip()
                for caption in self.loader.get_captions(image_id)
            )
            if self._object_count(image_id) == 0 and has_caption:
                return SampledImage(
                    image_id=image_id,
                    reason="Image with captions but no object annotations",
                )

        raise ValueError(
            "Cannot select a zero-object image: "
            "no images with captions and no object annotations"
        )

    def portrait_image(self) -> SampledImage:
        """Return the image with the smallest valid aspect ratio below 0.8."""
        candidates: list[tuple[float, int]] = []
        for image_id, image in self.loader.images_by_id.items():
            ratio = self._valid_aspect_ratio(image)
            if ratio is not None and ratio < 0.8:
                candidates.append((ratio, image_id))

        if not candidates:
            raise ValueError("No portrait images found")

        _, image_id = min(candidates, key=lambda item: (item[0], item[1]))
        return SampledImage(
            image_id=image_id,
            reason="Strong portrait-oriented example",
        )

    def landscape_image(self) -> SampledImage:
        """Return the image with the largest valid aspect ratio above 1.5."""
        candidates: list[tuple[float, int]] = []
        for image_id, image in self.loader.images_by_id.items():
            ratio = self._valid_aspect_ratio(image)
            if ratio is not None and ratio > 1.5:
                candidates.append((ratio, image_id))

        if not candidates:
            raise ValueError("No landscape images found")

        _, image_id = min(candidates, key=lambda item: (-item[0], item[1]))
        return SampledImage(
            image_id=image_id,
            reason="Strong landscape-oriented example",
        )

    def representative_samples(self) -> list[SampledImage]:
        """Return one example for each of the five qualitative sample types.

        The selected examples may overlap on small or unusually distributed
        datasets. COCO's full validation split should normally provide distinct
        examples for all five roles.
        """
        return [
            self.simplest_image(),
            self.most_complex_image(),
            self.zero_object_image(),
            self.portrait_image(),
            self.landscape_image(),
        ]
