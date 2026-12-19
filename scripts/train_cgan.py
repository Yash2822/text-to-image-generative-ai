
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.cgan_dataset import CGANShapeDataset
from src.models.cgan_discriminator import CGANDiscriminator
from src.models.cgan_generator import CGANGenerator
from src.training.cgan_trainer import CGANTrainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    # --------------------------------------------------
    # Experiment configuration
    # --------------------------------------------------

    seed = 42
    num_epochs = 50
    batch_size = 32
    num_samples_per_class = 1000
    image_size = 64

    generator_learning_rate = 0.0002
    discriminator_learning_rate = 0.0001

    beta1 = 0.5
    beta2 = 0.999
    noise_dim = 100
    generator_embedding_dim = 32
    discriminator_embedding_dim = 16

    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    dataset = CGANShapeDataset(
        num_samples_per_class=num_samples_per_class,
        image_size=image_size,
        seed=seed,
    )

    loader_generator = torch.Generator().manual_seed(seed)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    # --------------------------------------------------
    # Models
    # --------------------------------------------------

    generator = CGANGenerator(
        latent_dim=noise_dim,
        num_classes=dataset.num_classes,
        embedding_dim=generator_embedding_dim,
    )

    discriminator = CGANDiscriminator(
        image_size=image_size,
        num_classes=dataset.num_classes,
        label_embedding_dim=discriminator_embedding_dim,
    )

    trainer = CGANTrainer(
        generator=generator,
        discriminator=discriminator,
        device=device,
        noise_dim=noise_dim,
        generator_learning_rate=generator_learning_rate,
        discriminator_learning_rate=discriminator_learning_rate,
        beta1=beta1,
        beta2=beta2,
    )

    # --------------------------------------------------
    # Experiment information
    # --------------------------------------------------

    print("=== CGAN BATCH 2.1 TRAINING ===")
    print(f"Device: {device}")
    print(f"Total samples: {len(dataset)}")
    print(f"Samples per class: {num_samples_per_class}")
    print(f"Image size: {image_size}x{image_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Seed: {seed}")
    print(f"Generator learning rate: {generator_learning_rate}")
    print(f"Discriminator learning rate: {discriminator_learning_rate}")
    print()

    # --------------------------------------------------
    # Training
    # --------------------------------------------------

    history: list[dict[str, float | int]] = []

    metric_names = [
        "generator_loss",
        "discriminator_loss",
        "discriminator_real_loss",
        "discriminator_fake_loss",
        "discriminator_real_probability",
        "discriminator_fake_probability",
        "generator_fake_probability",
    ]

    for epoch in range(1, num_epochs + 1):
        epoch_metrics = {
            name: [] for name in metric_names
        }

        for images, labels in dataloader:
            metrics = trainer.train_step(images, labels)

            for name in metric_names:
                epoch_metrics[name].append(metrics[name])

        averages = {
            name: float(np.mean(values))
            for name, values in epoch_metrics.items()
        }

        history.append({
            "epoch": epoch,
            **averages,
        })

        print(
            f"Epoch {epoch:03d}/{num_epochs} | "
            f"G: {averages['generator_loss']:.4f} | "
            f"D: {averages['discriminator_loss']:.4f} | "
            f"D_real: {averages['discriminator_real_loss']:.4f} | "
            f"D_fake: {averages['discriminator_fake_loss']:.4f} | "
            f"D(x): {averages['discriminator_real_probability']:.4f} | "
            f"D(G(z)): {averages['discriminator_fake_probability']:.4f} | "
            f"G_fake: {averages['generator_fake_probability']:.4f}"
        )

    # --------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        checkpoint_dir / "cgan_shapes_phase3_batch2_1.pt"
    )

    # Never overwrite an existing experimental checkpoint.
    if checkpoint_path.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}. "
            "Choose a new filename to preserve the previous experiment."
        )

    checkpoint = {
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),

        "generator_optimizer_state_dict":
            trainer.generator_optimizer.state_dict(),

        "discriminator_optimizer_state_dict":
            trainer.discriminator_optimizer.state_dict(),

        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "noise_dim": noise_dim,
        "num_classes": dataset.num_classes,
        "class_names": dataset.CLASS_NAMES,
        "seed": seed,
        "image_size": image_size,
        "num_samples_per_class": num_samples_per_class,

        "generator_learning_rate": generator_learning_rate,
        "discriminator_learning_rate": discriminator_learning_rate,
        "beta1": beta1,
        "beta2": beta2,

        "architecture": {
            "generator": "conditional_feature_modulation",
            "generator_embedding_dim": generator_embedding_dim,
            "discriminator": "convolutional_conditional",
            "discriminator_embedding_dim": discriminator_embedding_dim,
        },

        "history": history,
        "loss": "BCEWithLogitsLoss",
        "experiment": "Batch 2.1 - discriminator learning rate adjustment",
    }

    torch.save(checkpoint, checkpoint_path)

    print()
    print("Training complete.")
    print(f"Checkpoint saved to: {checkpoint_path}")


if __name__ == "__main__":
    main()
