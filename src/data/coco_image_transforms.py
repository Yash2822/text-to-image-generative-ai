from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from PIL import Image


ImageRange = Literal["zero_one", "minus_one_one"]


class COCOResizePad:
    """Resize an RGB image without distortion, then pad it to a square tensor.

    The longer image edge is resized to ``image_size``. The shorter edge is
    scaled proportionally and centered on a square canvas. This retains the
    complete scene rather than cropping or stretching it.

    Output is a float32 CHW tensor in either [0, 1] or [-1, 1]. The transform
    intentionally performs no random augmentation, making validation and
    baseline data inspection deterministic.
    """

    def __init__(
        self,
        image_size: int,
        *,
        image_range: ImageRange = "zero_one",
        fill: int = 127,
        resample: Image.Resampling = Image.Resampling.LANCZOS,
    ) -> None:
        if isinstance(image_size, bool) or not isinstance(image_size, int):
            raise TypeError("image_size must be an integer")
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if image_range not in ("zero_one", "minus_one_one"):
            raise ValueError(
                "image_range must be 'zero_one' or 'minus_one_one'"
            )
        if isinstance(fill, bool) or not isinstance(fill, int):
            raise TypeError("fill must be an integer in [0, 255]")
        if not 0 <= fill <= 255:
            raise ValueError("fill must be in [0, 255]")
        if not isinstance(resample, Image.Resampling):
            raise TypeError("resample must be a PIL.Image.Resampling value")

        self.image_size = image_size
        self.image_range = image_range
        self.fill = fill
        self.resample = resample

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")

        image = image.convert("RGB")
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")

        scale = self.image_size / max(width, height)
        resized_width = max(1, min(self.image_size, round(width * scale)))
        resized_height = max(1, min(self.image_size, round(height * scale)))
        resized = image.resize(
            (resized_width, resized_height),
            resample=self.resample,
        )

        canvas = Image.new(
            "RGB",
            (self.image_size, self.image_size),
            color=(self.fill, self.fill, self.fill),
        )
        left = (self.image_size - resized_width) // 2
        top = (self.image_size - resized_height) // 2
        canvas.paste(resized, (left, top))

        array = np.asarray(canvas, dtype=np.float32)
        array = np.ascontiguousarray(array / 255.0)
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()

        if self.image_range == "minus_one_one":
            tensor = tensor.mul(2.0).sub(1.0)

        return tensor
