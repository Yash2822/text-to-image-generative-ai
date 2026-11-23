
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.models.cgan_generator import CGANGenerator
from src.models.shape_classifier import ShapeClassifier


# --------------------------------------------------
# Configuration
# --------------------------------------------------

CHECKPOINTS = {
    "Batch 2": Path("checkpoints/cgan_shapes_phase3_batch2.pt"),
    "Batch 2.1": Path("checkpoints/cgan_shapes_phase3_batch2_1.pt"),
}

CLASSIFIER_CHECKPOINT = Path(
    "checkpoints/shape_classifier_best.pt"
)

OUTPUT_PATH = Path(
    "evaluation_results/cgan_classifier_comparison.json"
)

CLASS_NAMES = ("circle", "square", "triangle")

SAMPLES_PER_CLASS = 500
LATENT_SEED = 42
CLASSIFIER_BATCH_SIZE = 64


# --------------------------------------------------
# Generator loading
# --------------------------------------------------

def load_generator(
    checkpoint_path: Path,
    device: torch.device,
) -> CGANGenerator:
    """Load a CGAN generator and infer its architecture."""

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"CGAN checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if "generator_state_dict" not in checkpoint:
        raise KeyError(
            f"Missing generator_state_dict in {checkpoint_path}"
        )

    state = checkpoint["generator_state_dict"]

    embedding_dim = int(
        state["label_embedding.weight"].shape[1]
    )

    num_classes = int(
        state["label_embedding.weight"].shape[0]
    )

    noise_dim = checkpoint.get("noise_dim")

    if noise_dim is None:
        noise_dim = (
            state["project.0.weight"].shape[1] - embedding_dim
        )

    generator = CGANGenerator(
        latent_dim=int(noise_dim),
        num_classes=num_classes,
        embedding_dim=embedding_dim,
    )

    generator.load_state_dict(state)
    generator.to(device)
    generator.eval()

    print(f"\nLoaded generator: {checkpoint_path}")
    print(f"Noise dimension: {noise_dim}")
    print(f"Embedding dimension: {embedding_dim}")
    print(f"Number of classes: {num_classes}")

    return generator


# --------------------------------------------------
# Classifier loading
# --------------------------------------------------

def load_classifier(
    checkpoint_path: Path,
    device: torch.device,
) -> ShapeClassifier:
    """Load the independently trained shape classifier."""

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Classifier checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    classifier = ShapeClassifier(num_classes=3).to(device)

    classifier.load_state_dict(
        checkpoint["model_state_dict"]
    )

    classifier.eval()

    print("\nLoaded independent shape classifier")
    print(f"Classifier checkpoint epoch: {checkpoint['epoch']}")

    return classifier


# --------------------------------------------------
# Generate fixed latent vectors
# --------------------------------------------------

def create_fixed_noise(
    latent_dim: int,
    samples_per_class: int,
    seed: int,
) -> dict[int, torch.Tensor]:
    """
    Generate fixed latent vectors.

    This follows the same CPU generator and class ordering
    used by compare_cgan_samples.py.
    """

    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)

    fixed_noise = {}

    for class_index in range(len(CLASS_NAMES)):
        fixed_noise[class_index] = torch.randn(
            samples_per_class,
            latent_dim,
            generator=rng,
            device="cpu",
        )

    return fixed_noise


# --------------------------------------------------
# Evaluate generated images
# --------------------------------------------------

@torch.inference_mode()
def evaluate_generator(
    generator: CGANGenerator,
    classifier: ShapeClassifier,
    fixed_noise: dict[int, torch.Tensor],
    device: torch.device,
) -> dict:
    """Generate samples and evaluate them using the classifier."""

    all_true_labels = []
    all_predictions = []
    all_probabilities = []

    for class_index, class_name in enumerate(CLASS_NAMES):

        noise = fixed_noise[class_index]

        print(
            f"Generating and evaluating {class_name}: "
            f"{len(noise)} samples"
        )

        for start in range(
            0,
            len(noise),
            CLASSIFIER_BATCH_SIZE,
        ):
            batch_noise = noise[
                start:start + CLASSIFIER_BATCH_SIZE
            ].to(device)

            labels = torch.full(
                (len(batch_noise),),
                class_index,
                dtype=torch.long,
                device=device,
            )

            # Generate images using the CGAN.
            generated_images = generator(
                batch_noise,
                labels,
            )

            # Validate generated image dimensions and range.
            if generated_images.ndim != 4:
                raise ValueError(
                    "Generator output must have shape [N, C, H, W]."
                )

            if generated_images.shape[1:] != (1, 64, 64):
                raise ValueError(
                    f"Unexpected generated image shape: "
                    f"{tuple(generated_images.shape)}"
                )

            if (
                generated_images.min().item() < 0
                or generated_images.max().item() > 1
            ):
                raise ValueError(
                    "Generated images must be in the [0, 1] range."
                )

            # Classify generated images.
            logits = classifier(generated_images)

            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)

            all_true_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().tolist()
            )

    true_labels = np.asarray(all_true_labels)
    predictions = np.asarray(all_predictions)
    probabilities = np.asarray(all_probabilities)

    # Probability assigned to the intended class.
    target_confidences = probabilities[
        np.arange(len(true_labels)),
        true_labels,
    ]

    # Confidence assigned to the classifier's predicted class.
    predicted_confidences = probabilities.max(axis=1)

    accuracy = accuracy_score(
        true_labels,
        predictions,
    )

    matrix = confusion_matrix(
        true_labels,
        predictions,
        labels=[0, 1, 2],
    )

    report = classification_report(
        true_labels,
        predictions,
        labels=[0, 1, 2],
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )

    per_class_results = {}

    for class_index, class_name in enumerate(CLASS_NAMES):
        class_mask = true_labels == class_index

        class_accuracy = accuracy_score(
            true_labels[class_mask],
            predictions[class_mask],
        )

        per_class_results[class_name] = {
            "intended_class_accuracy": float(class_accuracy),
            "mean_intended_class_probability": float(
                target_confidences[class_mask].mean()
            ),
            "mean_predicted_class_confidence": float(
                predicted_confidences[class_mask].mean()
            ),
            "samples": int(class_mask.sum()),
        }

    return {
        "overall_accuracy": float(accuracy),
        "overall_mean_intended_class_probability": float(
            target_confidences.mean()
        ),
        "overall_mean_predicted_class_confidence": float(
            predicted_confidences.mean()
        ),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class_results,
        "samples_evaluated": int(len(true_labels)),
    }


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main() -> None:

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("CGAN CLASSIFIER-BASED COMPARISON")
    print("=" * 65)

    print(f"Device: {device}")
    print(f"Samples per class: {SAMPLES_PER_CLASS}")
    print(f"Latent seed: {LATENT_SEED}")

    # Load independent classifier.
    classifier = load_classifier(
        CLASSIFIER_CHECKPOINT,
        device,
    )

    # Load both CGAN generators.
    generators = {}

    for name, checkpoint_path in CHECKPOINTS.items():
        generators[name] = load_generator(
            checkpoint_path,
            device,
        )

    generator2 = generators["Batch 2"]
    generator21 = generators["Batch 2.1"]

    # Ensure both generators have compatible architectures.
    if generator2.latent_dim != generator21.latent_dim:
        raise ValueError(
            "The generators have different latent dimensions."
        )

    if generator2.num_classes != generator21.num_classes:
        raise ValueError(
            "The generators have different class counts."
        )

    if generator2.num_classes != len(CLASS_NAMES):
        raise ValueError(
            "Unexpected number of generator classes."
        )

    # Create identical latent vectors for both generators.
    fixed_noise = create_fixed_noise(
        latent_dim=generator2.latent_dim,
        samples_per_class=SAMPLES_PER_CLASS,
        seed=LATENT_SEED,
    )

    results = {}

    for name, generator in generators.items():

        print("\n" + "=" * 65)
        print(f"Evaluating {name}")
        print("=" * 65)

        metrics = evaluate_generator(
            generator=generator,
            classifier=classifier,
            fixed_noise=fixed_noise,
            device=device,
        )

        results[name] = metrics

        print(
            f"\nOverall intended-class accuracy: "
            f"{metrics['overall_accuracy']:.4%}"
        )

        print(
            f"Mean intended-class probability: "
            f"{metrics['overall_mean_intended_class_probability']:.4f}"
        )

        print("\nPer-class results:")

        for class_name, class_metrics in metrics["per_class"].items():
            print(
                f"{class_name:10s} | "
                f"Accuracy: "
                f"{class_metrics['intended_class_accuracy']:.4%} | "
                f"Target probability: "
                f"{class_metrics['mean_intended_class_probability']:.4f}"
            )

        print("\nConfusion matrix:")
        print(np.array(metrics["confusion_matrix"]))

    # --------------------------------------------------
    # Compare checkpoints
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("BATCH COMPARISON")
    print("=" * 65)

    batch2_accuracy = results["Batch 2"]["overall_accuracy"]
    batch21_accuracy = results["Batch 2.1"]["overall_accuracy"]

    accuracy_difference = batch21_accuracy - batch2_accuracy

    print(f"Batch 2 accuracy:   {batch2_accuracy:.4%}")
    print(f"Batch 2.1 accuracy: {batch21_accuracy:.4%}")
    print(
        f"Accuracy difference: "
        f"{accuracy_difference * 100:+.2f} percentage points"
    )

    print("\nPer-class accuracy comparison:")

    for class_name in CLASS_NAMES:
        accuracy2 = results["Batch 2"]["per_class"][
            class_name
        ]["intended_class_accuracy"]

        accuracy21 = results["Batch 2.1"]["per_class"][
            class_name
        ]["intended_class_accuracy"]

        print(
            f"{class_name:10s} | "
            f"Batch 2: {accuracy2:.4%} | "
            f"Batch 2.1: {accuracy21:.4%} | "
            f"Difference: {(accuracy21 - accuracy2) * 100:+.2f} pp"
        )

    # --------------------------------------------------
    # Save report
    # --------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "experiment": "Independent classifier evaluation of CGAN checkpoints",
        "device": str(device),
        "classifier_checkpoint": str(CLASSIFIER_CHECKPOINT),
        "latent_seed": LATENT_SEED,
        "samples_per_class": SAMPLES_PER_CLASS,
        "total_samples_per_generator": (
            SAMPLES_PER_CLASS * len(CLASS_NAMES)
        ),
        "class_names": list(CLASS_NAMES),
        "results": results,
        "comparison": {
            "batch2_accuracy": batch2_accuracy,
            "batch21_accuracy": batch21_accuracy,
            "batch21_minus_batch2_accuracy": accuracy_difference,
        },
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print(f"Comparison report saved to: {OUTPUT_PATH}")
    print("CGAN classifier evaluation complete.")
    print("=" * 65)


if __name__ == "__main__":
    main()
