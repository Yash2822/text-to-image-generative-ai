
import pytest
import torch

from src.models.cgan_generator import CGANGenerator


def test_generator_output_shape():
    generator = CGANGenerator()

    noise = torch.randn(8, 100)
    labels = torch.randint(0, 3, (8,))

    output = generator(noise, labels)

    assert output.shape == (8, 1, 64, 64)


def test_generator_output_range():
    generator = CGANGenerator()

    noise = torch.randn(4, 100)
    labels = torch.tensor([0, 1, 2, 0])

    output = generator(noise, labels)

    assert torch.all(output >= 0.0)
    assert torch.all(output <= 1.0)


def test_generator_supports_all_classes():
    generator = CGANGenerator()

    noise = torch.randn(3, 100)
    labels = torch.tensor([0, 1, 2])

    output = generator(noise, labels)

    assert output.shape == (3, 1, 64, 64)
    assert torch.isfinite(output).all()


def test_generator_receives_gradients():
    generator = CGANGenerator()

    noise = torch.randn(4, 100)
    labels = torch.tensor([0, 1, 2, 0])

    output = generator(noise, labels)
    loss = output.mean()
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in generator.parameters()
        if parameter.requires_grad
    ]

    assert all(gradient is not None for gradient in gradients)
    assert any(
        torch.count_nonzero(gradient).item() > 0
        for gradient in gradients
    )


def test_generator_rejects_invalid_labels():
    generator = CGANGenerator()

    noise = torch.randn(2, 100)
    labels = torch.tensor([0, 3])

    with pytest.raises(ValueError):
        generator(noise, labels)


def test_generator_rejects_invalid_noise_dimensions():
    generator = CGANGenerator()

    noise = torch.randn(2, 50)
    labels = torch.tensor([0, 1])

    with pytest.raises(ValueError):
        generator(noise, labels)
