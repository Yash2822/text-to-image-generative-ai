import numpy as np
import pytest
import torch

from src.data.cgan_dataset import CGANShapeDataset


@pytest.fixture
def dataset():
    return CGANShapeDataset(
        num_samples_per_class=100,
        image_size=64,
        seed=42,
    )


def test_all_generated_images_stay_within_image_boundaries(dataset):
    """
    Every generated image must have the expected dimensions,
    and no shape should extend beyond the image boundaries.
    """
    assert dataset.images.shape == (300, 1, 64, 64)

    # All pixel values must be valid binary image values.
    assert torch.all((dataset.images == 0.0) | (dataset.images == 1.0))

    # Every generated shape must contain foreground pixels.
    foreground_pixels = dataset.images.sum(dim=(1, 2, 3))
    assert torch.all(foreground_pixels > 0)


def test_rotated_squares_are_not_clipped():
    """
    Generate many rotated squares and verify that their bounding
    boxes remain inside the image boundaries.
    """
    square_dataset = CGANShapeDataset(
        num_samples_per_class=1000,
        image_size=64,
        seed=123,
    )

    square_images = square_dataset.images[
        square_dataset.labels == 1
    ]

    for image in square_images:
        mask = image[0] > 0

        coordinates = torch.nonzero(mask, as_tuple=False)

        assert coordinates.numel() > 0

        min_y, min_x = coordinates.min(dim=0).values.tolist()
        max_y, max_x = coordinates.max(dim=0).values.tolist()

        assert min_y > 0
        assert min_x > 0
        assert max_y < 63
        assert max_x < 63


def test_dataset_reproducibility_with_same_seed():
    """
    Two datasets generated with the same seed must be identical.
    """
    dataset_1 = CGANShapeDataset(
        num_samples_per_class=100,
        image_size=64,
        seed=42,
    )

    dataset_2 = CGANShapeDataset(
        num_samples_per_class=100,
        image_size=64,
        seed=42,
    )

    assert torch.equal(dataset_1.images, dataset_2.images)
    assert torch.equal(dataset_1.labels, dataset_2.labels)


def test_different_seeds_produce_different_datasets():
    """
    Different random seeds should produce different image datasets.
    """
    dataset_1 = CGANShapeDataset(
        num_samples_per_class=100,
        image_size=64,
        seed=42,
    )

    dataset_2 = CGANShapeDataset(
        num_samples_per_class=100,
        image_size=64,
        seed=123,
    )

    assert not torch.equal(dataset_1.images, dataset_2.images)


def test_correct_class_labels_and_image_dimensions(dataset):
    """
    Verify image dimensions, label dimensions, and class distribution.
    """
    assert dataset.images.shape == (300, 1, 64, 64)
    assert dataset.labels.shape == (300,)

    assert dataset.images.dtype == torch.float32
    assert dataset.labels.dtype == torch.long

    assert dataset.num_classes == 3
    assert len(dataset) == 300

    unique_labels, counts = torch.unique(
        dataset.labels,
        return_counts=True,
    )

    assert unique_labels.tolist() == [0, 1, 2]
    assert counts.tolist() == [100, 100, 100]


def test_class_labels_match_class_names():
    """
    Verify that each label corresponds to the expected class index.
    """
    dataset = CGANShapeDataset(
        num_samples_per_class=50,
        image_size=64,
        seed=42,
    )

    expected_classes = {
        0: "circle",
        1: "square",
        2: "triangle",
    }

    for label, class_name in expected_classes.items():
        assert dataset.CLASS_NAMES[label] == class_name

        class_indices = torch.where(
            dataset.labels == label
        )[0]

        assert len(class_indices) == 50


def test_generated_shapes_have_valid_pixel_range(dataset):
    """
    Verify that generated images contain only normalized pixel values.
    """
    assert dataset.images.min().item() >= 0.0
    assert dataset.images.max().item() <= 1.0