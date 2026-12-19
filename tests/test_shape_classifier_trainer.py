
import torch
from torch import nn
from torch.utils.data import TensorDataset

from src.training.shape_classifier_trainer import (
    ShapeClassifierTrainer,
    create_data_loaders,
    create_stratified_splits,
)


def create_dummy_dataset(
    samples_per_class: int = 30,
) -> TensorDataset:
    """Create a small balanced dataset for trainer tests."""

    images = []
    labels = []

    for class_id in range(3):
        class_images = torch.randn(
            samples_per_class,
            1,
            4,
            4,
        )

        images.append(class_images)
        labels.extend([class_id] * samples_per_class)

    images = torch.cat(images, dim=0)
    labels = torch.tensor(labels, dtype=torch.long)

    return TensorDataset(images, labels)


def test_stratified_split_sizes():
    dataset = create_dummy_dataset(samples_per_class=100)

    train, val, test, _ = create_stratified_splits(
        dataset,
        train_ratio=0.70,
        val_ratio=0.15,
        seed=42,
    )

    assert len(train) == 210
    assert len(val) == 45
    assert len(test) == 45


def test_stratified_split_preserves_class_distribution():
    dataset = create_dummy_dataset(samples_per_class=100)

    train, val, test, _ = create_stratified_splits(
        dataset,
        seed=42,
    )

    for subset in (train, val, test):
        labels = [int(subset[index][1]) for index in range(len(subset))]

        assert labels.count(0) > 0
        assert labels.count(1) > 0
        assert labels.count(2) > 0


def test_split_is_reproducible():
    dataset = create_dummy_dataset()

    _, _, _, first_split = create_stratified_splits(
        dataset,
        seed=42,
    )

    _, _, _, second_split = create_stratified_splits(
        dataset,
        seed=42,
    )

    assert first_split == second_split


def test_splits_do_not_overlap():
    dataset = create_dummy_dataset()

    _, _, _, splits = create_stratified_splits(dataset)

    train_indices = set(splits["train"])
    val_indices = set(splits["validation"])
    test_indices = set(splits["test"])

    assert train_indices.isdisjoint(val_indices)
    assert train_indices.isdisjoint(test_indices)
    assert val_indices.isdisjoint(test_indices)

    assert len(
        train_indices | val_indices | test_indices
    ) == len(dataset)


def test_data_loaders_return_correct_batches():
    dataset = create_dummy_dataset()

    train, val, test, _ = create_stratified_splits(dataset)

    train_loader, val_loader, test_loader = create_data_loaders(
        train,
        val,
        test,
        batch_size=16,
        seed=42,
    )

    images, labels = next(iter(train_loader))

    assert images.shape == (16, 1, 4, 4)
    assert labels.shape == (16,)

    assert len(val_loader.dataset) == len(val)
    assert len(test_loader.dataset) == len(test)


def test_trainer_completes_training_and_saves_checkpoint(tmp_path):
    dataset = create_dummy_dataset(samples_per_class=30)

    train, val, _, _ = create_stratified_splits(dataset)

    train_loader, val_loader, _ = create_data_loaders(
        train,
        val,
        val,
        batch_size=16,
        seed=42,
    )

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16, 3),
    )

    checkpoint_path = tmp_path / "shape_classifier.pt"

    trainer = ShapeClassifierTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device="cpu",
        checkpoint_path=checkpoint_path,
        max_epochs=3,
        patience=3,
    )

    history = trainer.fit()

    assert len(history["train_loss"]) > 0
    assert len(history["val_loss"]) > 0
    assert checkpoint_path.exists()


def test_trainer_records_valid_metrics(tmp_path):
    dataset = create_dummy_dataset(samples_per_class=30)

    train, val, _, _ = create_stratified_splits(dataset)

    train_loader, val_loader, _ = create_data_loaders(
        train,
        val,
        val,
        batch_size=16,
        seed=42,
    )

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16, 3),
    )

    trainer = ShapeClassifierTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device="cpu",
        checkpoint_path=tmp_path / "classifier.pt",
        max_epochs=2,
    )

    history = trainer.fit()

    for metric_values in history.values():
        assert all(torch.isfinite(torch.tensor(metric_values)))
