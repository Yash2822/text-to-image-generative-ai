import torch

from src.data.cgan_dataset import CGANShapeDataset
from src.models.cgan_discriminator import CGANDiscriminator
from src.models.cgan_generator import CGANGenerator
from src.training.cgan_trainer import CGANTrainer


def test_trainer_initializes() -> None:
    generator, discriminator = CGANGenerator(), CGANDiscriminator()
    trainer = CGANTrainer(generator, discriminator, device="cpu")
    assert trainer.generator is generator
    assert trainer.discriminator is discriminator
    assert str(trainer.device) == "cpu"



def test_train_step_returns_finite_losses_and_updates_both_models() -> None:
    dataset = CGANShapeDataset(num_samples_per_class=2)

    generator = CGANGenerator()
    discriminator = CGANDiscriminator()

    trainer = CGANTrainer(
        generator,
        discriminator,
        device="cpu",
    )

    images = torch.stack([dataset[i][0] for i in range(2)])
    labels = torch.tensor([dataset[i][1] for i in range(2)])

    g_before = next(generator.parameters()).detach().clone()
    d_before = next(discriminator.parameters()).detach().clone()

    metrics = trainer.train_step(images, labels)

    expected_keys = {
        "generator_loss",
        "discriminator_loss",
        "discriminator_real_loss",
        "discriminator_fake_loss",
        "discriminator_real_probability",
        "discriminator_fake_probability",
        "generator_fake_probability",
    }

    assert set(metrics) == expected_keys

    for value in metrics.values():
        assert torch.isfinite(torch.tensor(value))

    g_after = next(generator.parameters()).detach()
    d_after = next(discriminator.parameters()).detach()

    assert not torch.equal(g_before, g_after)
    assert not torch.equal(d_before, d_after)



def test_train_step_supports_batch_size_one() -> None:
    dataset = CGANShapeDataset(num_samples_per_class=1)
    trainer = CGANTrainer(CGANGenerator(), CGANDiscriminator(), device="cpu")
    image, label = dataset[0]
    losses = trainer.train_step(image.unsqueeze(0), torch.tensor([label]))
    assert all(value >= 0.0 for value in losses.values())


def test_trainer_uses_separate_learning_rates():
    generator = CGANGenerator()
    discriminator = CGANDiscriminator()

    trainer = CGANTrainer(
        generator,
        discriminator,
        generator_learning_rate=0.0002,
        discriminator_learning_rate=0.0001,
    )

    assert (
        trainer.generator_optimizer.param_groups[0]["lr"]
        == 0.0002
    )

    assert (
        trainer.discriminator_optimizer.param_groups[0]["lr"]
        == 0.0001
    )


def test_train_step_returns_discriminator_diagnostics():
    dataset = CGANShapeDataset(
        num_samples_per_class=2,
        seed=42,
    )

    trainer = CGANTrainer(
        CGANGenerator(),
        CGANDiscriminator(),
        device="cpu",
        generator_learning_rate=0.0002,
        discriminator_learning_rate=0.0001,
    )

    images = dataset.images[:4]
    labels = dataset.labels[:4]

    metrics = trainer.train_step(images, labels)

    expected_keys = {
        "generator_loss",
        "discriminator_loss",
        "discriminator_real_loss",
        "discriminator_fake_loss",
        "discriminator_real_probability",
        "discriminator_fake_probability",
        "generator_fake_probability",
    }

    assert expected_keys.issubset(metrics.keys())

    for key in expected_keys:
        assert torch.isfinite(torch.tensor(metrics[key]))


def test_discriminator_diagnostics_are_valid_probabilities():
    dataset = CGANShapeDataset(
        num_samples_per_class=2,
        seed=42,
    )

    trainer = CGANTrainer(
        CGANGenerator(),
        CGANDiscriminator(),
        device="cpu",
    )

    metrics = trainer.train_step(
        dataset.images[:4],
        dataset.labels[:4],
    )

    probability_keys = [
        "discriminator_real_probability",
        "discriminator_fake_probability",
        "generator_fake_probability",
    ]

    for key in probability_keys:
        assert 0.0 <= metrics[key] <= 1.0
