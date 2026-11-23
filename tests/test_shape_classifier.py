
import pytest
import torch

from src.models.shape_classifier import ShapeClassifier


@pytest.fixture
def model():
    return ShapeClassifier(num_classes=3)


def test_output_shape(model):
    images = torch.randn(8, 1, 64, 64)

    outputs = model(images)

    assert outputs.shape == (8, 3)


def test_output_contains_logits(model):
    images = torch.randn(4, 1, 64, 64)

    outputs = model(images)

    assert torch.isfinite(outputs).all()


def test_supports_batch_size_one(model):
    model.eval()

    images = torch.randn(1, 1, 64, 64)

    with torch.no_grad():
        outputs = model(images)

    assert outputs.shape == (1, 3)


def test_rejects_invalid_dimensions(model):
    images = torch.randn(4, 64, 64)

    with pytest.raises(ValueError):
        model(images)


def test_rejects_multiple_channels(model):
    images = torch.randn(4, 3, 64, 64)

    with pytest.raises(ValueError):
        model(images)


def test_parameter_count_is_reasonable(model):
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert parameter_count < 500_000
    assert parameter_count > 0


def test_supports_different_image_sizes(model):
    model.eval()

    images = torch.randn(2, 1, 80, 80)

    with torch.no_grad():
        outputs = model(images)

    assert outputs.shape == (2, 3)
