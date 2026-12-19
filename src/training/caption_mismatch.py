from __future__ import annotations

from itertools import permutations
from typing import Sequence

import torch


def build_mismatched_caption_indices(
    image_ids: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """Return a deterministic batch permutation assigning every image a wrong caption.

    A destination sample may only receive a caption from a different COCO image.
    The fast path checks cyclic shifts first. Small batches fall back to an exact
    permutation search, which handles repeated image IDs without silently
    constructing false-negative pairs from two captions of the same image.

    Args:
        image_ids: One image ID per caption/image pair in the training batch.

    Returns:
        Long tensor ``indices`` where ``indices[i]`` selects the wrong caption
        for image ``i``. The returned tensor is on CPU; callers move it to the
        embedding device before indexing.

    Raises:
        ValueError: If fewer than two items are supplied or no valid one-to-one
            mismatched assignment exists for the batch.
    """
    if isinstance(image_ids, torch.Tensor):
        if image_ids.ndim != 1:
            raise ValueError("image_ids must be one-dimensional")
        ids = [int(value) for value in image_ids.detach().cpu().tolist()]
    else:
        ids = [int(value) for value in image_ids]

    batch_size = len(ids)
    if batch_size < 2:
        raise ValueError("mismatched captions require a batch size of at least 2")

    # Most batches have unique image IDs, so one cyclic shift is sufficient.
    for shift in range(1, batch_size):
        candidate = [(index + shift) % batch_size for index in range(batch_size)]
        if all(ids[index] != ids[source] for index, source in enumerate(candidate)):
            return torch.tensor(candidate, dtype=torch.long)

    # COCO caption rows can repeat an image ID. For small training batches,
    # search exactly rather than accidentally treating another caption of the
    # same image as a negative example.
    if batch_size <= 8:
        for candidate in permutations(range(batch_size)):
            if all(
                index != source and ids[index] != ids[source]
                for index, source in enumerate(candidate)
            ):
                return torch.tensor(candidate, dtype=torch.long)

    raise ValueError(
        "Could not construct a one-to-one mismatched-caption assignment. "
        "The batch may contain too many captions from the same image; "
        "use a larger batch or resample."
    )
