
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader

from src.data.cgan_dataset import CGANShapeDataset
from src.models.shape_classifier import ShapeClassifier
from src.training.shape_classifier_trainer import (
    create_data_loaders,
    create_stratified_splits,
)


def evaluate(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the classifier without updating its parameters."""

    model.eval()

    criterion = torch.nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_predictions = []
    all_confidences = []
    all_images = []

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)

            logits = model(images)
            loss = criterion(logits, labels)

            probabilities = torch.softmax(logits, dim=1)
            confidences, predictions = probabilities.max(dim=1)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())
            all_images.extend(images.cpu())

    if total_samples == 0:
        raise ValueError("Test DataLoader is empty.")

    average_loss = total_loss / total_samples

    return (
        average_loss,
        np.array(all_labels),
        np.array(all_predictions),
        np.array(all_confidences),
        torch.stack(all_images).numpy(),
    )


def save_confusion_matrix(
    matrix: np.ndarray,
    class_names: tuple[str, ...],
    output_path: Path,
) -> None:
    """Save a labelled confusion matrix."""

    figure, axis = plt.subplots(figsize=(7, 6))

    image = axis.imshow(matrix, interpolation="nearest")
    figure.colorbar(image, ax=axis)

    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Shape Classifier Test Confusion Matrix",
    )

    plt.setp(
        axis.get_xticklabels(),
        rotation=30,
        ha="right",
        rotation_mode="anchor",
    )

    threshold = matrix.max() / 2 if matrix.size else 0

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def save_misclassified_images(
    images: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    confidences: np.ndarray,
    class_names: tuple[str, ...],
    output_path: Path,
    max_images: int = 25,
) -> int:
    """Save a grid of incorrectly classified test images."""

    incorrect_indices = np.flatnonzero(labels != predictions)
    selected_indices = incorrect_indices[:max_images]

    if len(selected_indices) == 0:
        print("No misclassified images to visualize.")
        return 0

    columns = 5
    rows = int(np.ceil(len(selected_indices) / columns))

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(15, 3 * rows),
    )

    axes = np.array(axes).reshape(-1)

    for axis in axes:
        axis.axis("off")

    for axis, index in zip(axes, selected_indices):
        axis.imshow(images[index, 0], cmap="gray", vmin=0, vmax=1)

        true_name = class_names[int(labels[index])]
        predicted_name = class_names[int(predictions[index])]

        axis.set_title(
            f"True: {true_name}\n"
            f"Pred: {predicted_name}\n"
            f"Confidence: {confidences[index]:.3f}",
            fontsize=9,
        )
        axis.axis("off")

    figure.suptitle("Misclassified Test Images", fontsize=14)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)

    return len(incorrect_indices)


def main() -> None:
    # --------------------------------------------------
    # Configuration
    # --------------------------------------------------

    SEED = 42
    SAMPLES_PER_CLASS = 3000
    IMAGE_SIZE = 64
    BATCH_SIZE = 64

    CHECKPOINT_PATH = Path(
        "checkpoints/shape_classifier_best.pt"
    )

    OUTPUT_DIR = Path(
        "evaluation_results/shape_classifier_test"
    )

    REPORT_PATH = OUTPUT_DIR / "test_report.json"
    CONFUSION_MATRIX_PATH = OUTPUT_DIR / "confusion_matrix.png"
    MISCLASSIFIED_PATH = OUTPUT_DIR / "misclassified_images.png"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    # --------------------------------------------------
    # Recreate the exact dataset and split
    # --------------------------------------------------

    dataset = CGANShapeDataset(
        num_samples_per_class=SAMPLES_PER_CLASS,
        image_size=IMAGE_SIZE,
        seed=SEED,
    )

    _, val_dataset, test_dataset, split_indices = (
        create_stratified_splits(
            dataset,
            train_ratio=0.70,
            val_ratio=0.15,
            seed=SEED,
        )
    )

    print(f"Total dataset samples: {len(dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Verify that the reconstructed test indices match
    # the indices saved during the original training run.
    split_path = Path(
        "evaluation_results/shape_classifier_data_split.json"
    )

    if not split_path.exists():
        raise FileNotFoundError(
            f"Original split file not found: {split_path}"
        )

    with split_path.open("r", encoding="utf-8") as file:
        saved_split = json.load(file)

    if saved_split["test_indices"] != split_indices["test"]:
        raise RuntimeError(
            "Reconstructed test split does not match the "
            "original training split. Evaluation aborted."
        )

    if saved_split["seed"] != SEED:
        raise RuntimeError("Dataset seed does not match.")

    print("Original test split verified.")

    # --------------------------------------------------
    # DataLoader
    # --------------------------------------------------

    # The training and validation loaders are not needed here.
    _, _, test_loader = create_data_loaders(
        train_dataset=test_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        batch_size=BATCH_SIZE,
        seed=SEED,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # --------------------------------------------------
    # Load the best checkpoint
    # --------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    model = ShapeClassifier(num_classes=3).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint from epoch: {checkpoint['epoch']}")
    print(
        f"Checkpoint best validation loss: "
        f"{checkpoint['best_val_loss']:.6f}"
    )

    # --------------------------------------------------
    # Test evaluation
    # --------------------------------------------------

    (
        test_loss,
        true_labels,
        predictions,
        confidences,
        images,
    ) = evaluate(model, test_loader, device)

    accuracy = accuracy_score(true_labels, predictions)

    class_names = CGANShapeDataset.CLASS_NAMES

    report = classification_report(
        true_labels,
        predictions,
        labels=[0, 1, 2],
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        true_labels,
        predictions,
        labels=[0, 1, 2],
    )

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("SHAPE CLASSIFIER TEST RESULTS")
    print("=" * 60)

    print(f"Test loss:     {test_loss:.6f}")
    print(f"Test accuracy: {accuracy:.6f} ({accuracy * 100:.2f}%)")

    print("\nClassification report:")
    print(
        classification_report(
            true_labels,
            predictions,
            labels=[0, 1, 2],
            target_names=list(class_names),
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(matrix)

    # --------------------------------------------------
    # Save visualizations
    # --------------------------------------------------

    save_confusion_matrix(
        matrix,
        class_names,
        CONFUSION_MATRIX_PATH,
    )

    misclassified_count = save_misclassified_images(
        images,
        true_labels,
        predictions,
        confidences,
        class_names,
        MISCLASSIFIED_PATH,
    )

    # --------------------------------------------------
    # Save JSON report
    # --------------------------------------------------

    results = {
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_validation_loss": float(checkpoint["best_val_loss"]),
        "dataset_seed": SEED,
        "test_samples": len(test_dataset),
        "test_loss": float(test_loss),
        "test_accuracy": float(accuracy),
        "misclassified_samples": int(misclassified_count),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nSaved evaluation artifacts:")
    print(f"Report:            {REPORT_PATH}")
    print(f"Confusion matrix:  {CONFUSION_MATRIX_PATH}")

    if misclassified_count > 0:
        print(f"Misclassified:     {MISCLASSIFIED_PATH}")

    print("=" * 60)


if __name__ == "__main__":
    main()
