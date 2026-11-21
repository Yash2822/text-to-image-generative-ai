import pytest
import torch

from src.models.cgan_discriminator import CGANDiscriminator


def test_discriminator_output_shape() -> None:
    model = CGANDiscriminator()
    output = model(torch.rand(4, 1, 64, 64), torch.tensor([0, 1, 2, 0]))
    assert output.shape == (4, 1)

def test_discriminator_returns_logits_not_probabilities() -> None:
    model = CGANDiscriminator()

    # Force the final linear layer to produce a known logit.
    final_layer = model.classifier[-1]

    torch.nn.init.zeros_(final_layer.weight)
    torch.nn.init.constant_(final_layer.bias, 2.0)

    output = model(
        torch.rand(8, 1, 64, 64),
        torch.randint(0, 3, (8,)),
    )

    assert torch.allclose(
        output,
        torch.full((8, 1), 2.0),
    )

    # A sigmoid would convert 2.0 into approximately 0.881.
    assert torch.all(output > 1.0)


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_discriminator_supports_batch_sizes(batch_size: int) -> None:
    model = CGANDiscriminator()
    output = model(
        torch.rand(batch_size, 1, 64, 64),
        torch.randint(0, 3, (batch_size,)),
    )
    assert output.shape == (batch_size, 1)


def test_discriminator_rejects_invalid_label_shape() -> None:
    model = CGANDiscriminator()
    with pytest.raises(ValueError):
        model(torch.rand(4, 1, 64, 64), torch.tensor([[0, 1], [2, 0]]))


def test_discriminator_rejects_invalid_image_shape() -> None:
    model = CGANDiscriminator()
    with pytest.raises(ValueError):
        model(torch.rand(4, 64, 64), torch.tensor([0, 1, 2, 0]))

def test_convolutional_discriminator_output_shape():
    discriminator = CGANDiscriminator()

    images = torch.rand(8, 1, 64, 64)
    labels = torch.randint(0, 3, (8,))

    output = discriminator(images, labels)

    assert output.shape == (8, 1)


def test_discriminator_supports_all_class_labels():
    discriminator = CGANDiscriminator()
    images = torch.rand(3, 1, 64, 64)
    labels = torch.tensor([0, 1, 2])

    output = discriminator(images, labels)

    assert output.shape == (3, 1)
    assert torch.isfinite(output).all()


def test_discriminator_parameters_receive_gradients():
    discriminator = CGANDiscriminator()

    images = torch.rand(4, 1, 64, 64)
    labels = torch.tensor([0, 1, 2, 0])

    output = discriminator(images, labels)
    loss = output.mean()
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in discriminator.parameters()
        if parameter.requires_grad
    ]

    assert all(gradient is not None for gradient in gradients)
    assert any(torch.count_nonzero(gradient).item() > 0 for gradient in gradients)