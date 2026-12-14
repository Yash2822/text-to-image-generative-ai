from __future__ import annotations

import pytest
import torch

from src.training.caption_mismatch import build_mismatched_caption_indices


def test_unique_image_ids_receive_a_deterministic_cyclic_mismatch() -> None:
    image_ids = torch.tensor([10, 20, 30, 40])
    indices = build_mismatched_caption_indices(image_ids)

    assert indices.tolist() == [1, 2, 3, 0]
    assert all(image_ids[i].item() != image_ids[j].item() for i, j in enumerate(indices))


def test_duplicate_image_ids_use_an_exact_valid_assignment() -> None:
    image_ids = torch.tensor([10, 10, 20, 30])
    indices = build_mismatched_caption_indices(image_ids)

    assert sorted(indices.tolist()) == [0, 1, 2, 3]
    assert all(image_ids[i].item() != image_ids[j].item() for i, j in enumerate(indices))


def test_no_valid_assignment_is_rejected() -> None:
    with pytest.raises(ValueError, match="Could not construct"):
        build_mismatched_caption_indices([10, 10, 10, 20])


def test_single_item_batch_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        build_mismatched_caption_indices([10])
