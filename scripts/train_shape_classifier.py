
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from src.data.cgan_dataset import CGANShapeDataset
from src.models.shape_classifier import ShapeClassifier
from src.training.shape_classifier_trainer import (
    ShapeClassifierTrainer,
    create_data_loaders,
    create_stratified_splits,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    # --------------------------------------------------
    # Configuration
    # --------------------------------------------------

    SEED = 42
    SAMPLES_PER_CLASS = 3000
    IMAGE_SIZE = 64
    BATCH_SIZE = 64
    MAX_EPOCHS = 30
    PATIENCE = 7
    LEARNING_RATE = 0.001

    CHECKPOINT_PATH = Path(
        "checkpoints/shape_classifier_best.pt"
    )

    HISTORY_PATH = Path(
        "evaluation_results/shape_classifier_training_history.json"
    )

    SPLIT_PATH = Path(
        "evaluation_results/shape_classifier_data_split.json"
    )

    # --------------------------------------------------
    # Reproducibility and device
    # --------------------------------------------------

    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    dataset = CGANShapeDataset(
        num_samples_per_class=SAMPLES_PER_CLASS,
        image_size=IMAGE_SIZE,
        seed=SEED,
    )

    print(f"Total dataset samples: {len(dataset)}")

    # --------------------------------------------------
    # Stratified train / validation / test split
    # --------------------------------------------------

    train_dataset, val_dataset, test_dataset, split_indices = (
        create_stratified_splits(
            dataset,
            train_ratio=0.70,
            val_ratio=0.15,
            seed=SEED,
        )
    )

    print(f"Training samples:   {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples:       {len(test_dataset)}")

    # Save split indices so the experiment can be reproduced.
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with SPLIT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "seed": SEED,
                "dataset_size": len(dataset),
                "train_indices": split_indices["train"],
                "validation_indices": split_indices["validation"],
                "test_indices": split_indices["test"],
            },
            file,
            indent=4,
        )

    # --------------------------------------------------
    # DataLoaders
    # --------------------------------------------------

    train_loader, val_loader, test_loader = create_data_loaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        batch_size=BATCH_SIZE,
        seed=SEED,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # The test loader is deliberately not passed to the trainer.
    # It will only be used after model selection is complete.

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = ShapeClassifier(num_classes=3)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Model parameters: {total_parameters:,}")

    # --------------------------------------------------
    # Trainer
    # --------------------------------------------------

    trainer = ShapeClassifierTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_path=CHECKPOINT_PATH,
        learning_rate=LEARNING_RATE,
        weight_decay=1e-4,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        min_delta=1e-4,
    )

    history = trainer.fit()

    # --------------------------------------------------
    # Save training history
    # --------------------------------------------------

    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    with HISTORY_PATH.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print(f"\nTraining history saved to: {HISTORY_PATH}")
    print(f"Data split saved to: {SPLIT_PATH}")

    # Keep test_loader unused here.
    # Test evaluation is a separate experiment stage.


if __name__ == "__main__":
    main()
