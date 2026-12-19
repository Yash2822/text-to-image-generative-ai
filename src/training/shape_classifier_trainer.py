
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.model_selection import train_test_split



def create_stratified_splits(
    dataset: Dataset,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[Subset, Subset, Subset, dict[str, list[int]]]:
    """
    Split a labelled dataset into train, validation and test subsets.

    Uses explicit integer split sizes to avoid floating-point
    rounding errors in train_test_split.
    """
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")

    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1.")

    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be less than 1.")

    dataset_size = len(dataset)

    train_count = round(dataset_size * train_ratio)
    val_count = round(dataset_size * val_ratio)
    test_count = dataset_size - train_count - val_count

    if min(train_count, val_count, test_count) <= 0:
        raise ValueError("Each dataset split must contain at least one sample.")

    labels = [int(dataset[index][1]) for index in range(dataset_size)]
    indices = list(range(dataset_size))

    train_indices, remaining_indices = train_test_split(
        indices,
        train_size=train_count,
        test_size=dataset_size - train_count,
        random_state=seed,
        stratify=labels,
    )

    remaining_labels = [
        labels[index] for index in remaining_indices
    ]

    val_indices, test_indices = train_test_split(
        remaining_indices,
        train_size=val_count,
        test_size=test_count,
        random_state=seed,
        stratify=remaining_labels,
    )

    split_indices = {
        "train": train_indices,
        "validation": val_indices,
        "test": test_indices,
    }

    return (
        Subset(dataset, train_indices),
        Subset(dataset, val_indices),
        Subset(dataset, test_indices),
        split_indices,
    )

def create_data_loaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int = 64,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create reproducible DataLoaders for all three dataset splits."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader


class ShapeClassifierTrainer:
    """Training and validation pipeline for the shape classifier."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device | str,
        checkpoint_path: str | Path,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4,
        max_epochs: int = 30,
        patience: int = 7,
        min_delta: float = 1e-4,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if max_epochs <= 0:
            raise ValueError("max_epochs must be positive.")

        if patience <= 0:
            raise ValueError("patience must be positive.")

        self.device = torch.device(device)
        self.model = model.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
        )

        self.max_epochs = max_epochs
        self.patience = patience
        self.min_delta = min_delta

        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.epochs_without_improvement = 0

        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
            "learning_rate": [],
        }

    def _run_epoch(
        self,
        loader: DataLoader,
        training: bool,
    ) -> tuple[float, float]:
        if training:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        context = torch.enable_grad() if training else torch.inference_mode()

        with context:
            for images, labels in loader:
                images = images.to(self.device, dtype=torch.float32)
                labels = labels.to(self.device, dtype=torch.long)

                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                logits = self.model(images)
                loss = self.criterion(logits, labels)

                if training:
                    loss.backward()
                    self.optimizer.step()

                batch_size = labels.size(0)

                total_loss += loss.item() * batch_size
                predictions = logits.argmax(dim=1)
                correct_predictions += (predictions == labels).sum().item()
                total_samples += batch_size

        if total_samples == 0:
            raise ValueError("The supplied DataLoader is empty.")

        average_loss = total_loss / total_samples
        accuracy = correct_predictions / total_samples

        return average_loss, accuracy

    def _save_checkpoint(self, epoch: int) -> None:
        checkpoint: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "model_config": {
                "num_classes": 3,
            },
        }

        temporary_path = self.checkpoint_path.with_suffix(
            self.checkpoint_path.suffix + ".tmp"
        )

        torch.save(checkpoint, temporary_path)
        temporary_path.replace(self.checkpoint_path)

    def fit(self) -> dict[str, list[float]]:
        """Train the model and save the checkpoint with the best validation loss."""

        for epoch in range(1, self.max_epochs + 1):
            train_loss, train_accuracy = self._run_epoch(
                self.train_loader,
                training=True,
            )

            val_loss, val_accuracy = self._run_epoch(
                self.val_loader,
                training=False,
            )

            self.scheduler.step(val_loss)

            current_lr = self.optimizer.param_groups[0]["lr"]

            self.history["train_loss"].append(train_loss)
            self.history["train_accuracy"].append(train_accuracy)
            self.history["val_loss"].append(val_loss)
            self.history["val_accuracy"].append(val_accuracy)
            self.history["learning_rate"].append(current_lr)

            improved = val_loss < self.best_val_loss - self.min_delta

            if improved:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch)
            else:
                self.epochs_without_improvement += 1

            print(
                f"Epoch [{epoch:02d}/{self.max_epochs}] "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_accuracy:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_accuracy:.4f} | "
                f"LR: {current_lr:.6f}"
            )

            if self.epochs_without_improvement >= self.patience:
                print(
                    f"Early stopping at epoch {epoch}. "
                    f"Best epoch: {self.best_epoch}."
                )
                break

        print(f"\nBest validation loss: {self.best_val_loss:.4f}")
        print(f"Best epoch: {self.best_epoch}")
        print(f"Checkpoint saved to: {self.checkpoint_path}")

        return self.history
