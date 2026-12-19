
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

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

OUTPUT_DIR = Path(
    "evaluation_results/conditional_sensitivity"
)

CLASS_NAMES = ("circle", "square", "triangle")

SAMPLES = 500
SEED = 42
BATCH_SIZE = 64
VISUAL_SAMPLES = 12
MASK_THRESHOLD = 0.5


# --------------------------------------------------
# Model loading
# --------------------------------------------------

def load_generator(
    checkpoint_path: Path,
    device: torch.device,
) -> CGANGenerator:
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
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

    if generator.num_classes != len(CLASS_NAMES):
        raise ValueError("Unexpected generator class count.")

    print(f"Loaded generator: {checkpoint_path}")
    print(f"Latent dimension: {generator.latent_dim}")

    return generator


def load_classifier(
    checkpoint_path: Path,
    device: torch.device,
) -> ShapeClassifier:
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    classifier = ShapeClassifier(num_classes=3).to(device)
    classifier.load_state_dict(checkpoint["model_state_dict"])
    classifier.eval()

    print(
        f"Loaded classifier from epoch "
        f"{checkpoint['epoch']}"
    )

    return classifier


# --------------------------------------------------
# Fixed latent vectors
# --------------------------------------------------

def create_fixed_noise(
    latent_dim: int,
    samples: int,
    seed: int,
) -> torch.Tensor:
    """Create one shared latent vector set for all three labels."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    return torch.randn(
        samples,
        latent_dim,
        generator=generator,
        device="cpu",
    )


# --------------------------------------------------
# Generate all conditions
# --------------------------------------------------

@torch.inference_mode()
def generate_all_conditions(
    generator: CGANGenerator,
    noise: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Generate all three class conditions for every latent vector.

    Output shape:
        [samples, classes, 1, 64, 64]
    """

    all_outputs = []

    for class_index in range(len(CLASS_NAMES)):
        class_outputs = []

        for start in range(0, len(noise), batch_size):
            batch_noise = noise[start:start + batch_size].to(device)

            labels = torch.full(
                (len(batch_noise),),
                class_index,
                dtype=torch.long,
                device=device,
            )

            images = generator(batch_noise, labels)

            if images.shape[1:] != (1, 64, 64):
                raise ValueError(
                    f"Unexpected output shape: {tuple(images.shape)}"
                )

            class_outputs.append(images.cpu())

        all_outputs.append(torch.cat(class_outputs, dim=0))

    # [classes, samples, 1, H, W]
    outputs = torch.stack(all_outputs, dim=1)

    return outputs


# --------------------------------------------------
# Geometry and pixel metrics
# --------------------------------------------------

def calculate_pair_metrics(
    images_a: np.ndarray,
    images_b: np.ndarray,
) -> dict[str, float]:
    """
    Compare two sets of generated images using paired latent vectors.

    Images have shape [N, 1, H, W].
    """

    if images_a.shape != images_b.shape:
        raise ValueError("Paired image arrays must have matching shapes.")

    mae_per_image = np.abs(images_a - images_b).mean(axis=(1, 2, 3))

    masks_a = images_a >= MASK_THRESHOLD
    masks_b = images_b >= MASK_THRESHOLD

    intersection = np.logical_and(
        masks_a,
        masks_b,
    ).sum(axis=(1, 2, 3))

    union = np.logical_or(
        masks_a,
        masks_b,
    ).sum(axis=(1, 2, 3))

    iou_per_image = np.divide(
        intersection,
        union,
        out=np.ones_like(intersection, dtype=np.float64),
        where=union != 0,
    )

    area_a = masks_a.mean(axis=(1, 2, 3))
    area_b = masks_b.mean(axis=(1, 2, 3))

    area_difference = np.abs(area_a - area_b)

    changed_fraction = (
        np.abs(images_a - images_b) > 0.1
    ).mean(axis=(1, 2, 3))

    return {
        "mean_pixel_mae": float(mae_per_image.mean()),
        "mean_binary_mask_iou": float(iou_per_image.mean()),
        "mean_foreground_area_difference": float(
            area_difference.mean()
        ),
        "mean_changed_pixel_fraction": float(
            changed_fraction.mean()
        ),
    }


def calculate_classifier_metrics(
    outputs: torch.Tensor,
    classifier: ShapeClassifier,
    device: torch.device,
) -> dict:
    """Classify generated outputs under every requested condition."""

    samples, classes = outputs.shape[:2]

    predictions = []
    probabilities = []

    with torch.inference_mode():
        for class_index in range(classes):
            class_images = outputs[:, class_index]

            class_predictions = []
            class_probabilities = []

            for start in range(0, samples, BATCH_SIZE):
                images = class_images[
                    start:start + BATCH_SIZE
                ].to(device)

                logits = classifier(images)
                probs = torch.softmax(logits, dim=1)

                class_predictions.append(
                    probs.argmax(dim=1).cpu()
                )

                class_probabilities.append(probs.cpu())

            predictions.append(
                torch.cat(class_predictions).numpy()
            )

            probabilities.append(
                torch.cat(class_probabilities).numpy()
            )

    predictions = np.stack(predictions, axis=1)
    probabilities = np.stack(probabilities, axis=1)

    per_class = {}

    for class_index, class_name in enumerate(CLASS_NAMES):
        target_probabilities = probabilities[
            :, class_index, class_index
        ]

        per_class[class_name] = {
            "intended_class_accuracy": float(
                (predictions[:, class_index] == class_index).mean()
            ),
            "mean_intended_class_probability": float(
                target_probabilities.mean()
            ),
            "mean_predicted_class_confidence": float(
                probabilities[:, class_index, :].max(axis=1).mean()
            ),
        }

    return {
        "per_requested_class": per_class,
        "predictions": predictions,
        "probabilities": probabilities,
    }


# --------------------------------------------------
# Visual output
# --------------------------------------------------

def save_condition_grid(
    outputs: torch.Tensor,
    output_path: Path,
    number_of_samples: int = 12,
) -> None:
    """
    Save a grid where each row uses the same latent vector.

    Columns: circle, square, triangle.
    """

    selected = outputs[:number_of_samples]

    tile_size = selected.shape[-1]
    gap = 8
    margin = 16
    title_height = 30
    label_height = 22

    columns = len(CLASS_NAMES)
    rows = len(selected)

    width = (
        margin * 2
        + columns * tile_size
        + (columns - 1) * gap
    )

    height = (
        margin * 2
        + title_height
        + label_height
        + rows * tile_size
        + (rows - 1) * gap
    )

    canvas = Image.new(
        "RGB",
        (width, height),
        color=(35, 35, 35),
    )

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text(
        (margin, margin),
        "Same latent vector across all three conditions",
        fill="white",
        font=font,
    )

    grid_y = margin + title_height + label_height

    for column, class_name in enumerate(CLASS_NAMES):
        x = margin + column * (tile_size + gap)

        draw.text(
            (x, margin + title_height),
            class_name,
            fill="white",
            font=font,
        )

    for row in range(rows):
        for column in range(columns):
            image = (
                selected[row, column, 0]
                .clamp(0, 1)
                .mul(255)
                .byte()
                .numpy()
            )

            pil_image = Image.fromarray(
                image,
                mode="L",
            ).convert("RGB")

            x = margin + column * (tile_size + gap)
            y = grid_y + row * (tile_size + gap)

            canvas.paste(pil_image, (x, y))

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    canvas.save(output_path)

    print(f"Saved visual grid: {output_path}")


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def main() -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("CGAN CONDITIONAL SENSITIVITY EXPERIMENT")
    print("=" * 65)

    print(f"Device: {device}")
    print(f"Samples: {SAMPLES}")
    print(f"Latent seed: {SEED}")

    classifier = load_classifier(
        CLASSIFIER_CHECKPOINT,
        device,
    )

    generators = {}

    for name, checkpoint_path in CHECKPOINTS.items():
        generators[name] = load_generator(
            checkpoint_path,
            device,
        )

    generator2 = generators["Batch 2"]
    generator21 = generators["Batch 2.1"]

    if generator2.latent_dim != generator21.latent_dim:
        raise ValueError("Generator latent dimensions do not match.")

    if generator2.num_classes != generator21.num_classes:
        raise ValueError("Generator class counts do not match.")

    noise = create_fixed_noise(
        latent_dim=generator2.latent_dim,
        samples=SAMPLES,
        seed=SEED,
    )

    all_results = {}

    generated_outputs = {}

    for name, generator in generators.items():
        print("\n" + "=" * 65)
        print(f"Evaluating {name}")
        print("=" * 65)

        outputs = generate_all_conditions(
            generator=generator,
            noise=noise,
            batch_size=BATCH_SIZE,
            device=device,
        )

        generated_outputs[name] = outputs

        print(f"Generated tensor shape: {tuple(outputs.shape)}")

        # Classifier response to each requested label.
        classifier_results = calculate_classifier_metrics(
            outputs,
            classifier,
            device,
        )

        # Compare every pair of requested labels using the same noise.
        pairwise_results = {}

        pairs = (
            (0, 1),
            (0, 2),
            (1, 2),
        )

        for first, second in pairs:
            first_name = CLASS_NAMES[first]
            second_name = CLASS_NAMES[second]

            pair_name = f"{first_name}_vs_{second_name}"

            metrics = calculate_pair_metrics(
                outputs[:, first].numpy(),
                outputs[:, second].numpy(),
            )

            pairwise_results[pair_name] = metrics

            print(f"\n{pair_name}:")

            for metric_name, value in metrics.items():
                print(f"  {metric_name}: {value:.6f}")

        # How often does the predicted class change
        # when the requested condition changes?
        predictions = classifier_results["predictions"]

        prediction_changes = {}

        for first, second in pairs:
            pair_name = (
                f"{CLASS_NAMES[first]}_vs_{CLASS_NAMES[second]}"
            )

            prediction_changes[pair_name] = float(
                (
                    predictions[:, first]
                    != predictions[:, second]
                ).mean()
            )

        print("\nClassifier results:")

        for class_name, metrics in (
            classifier_results["per_requested_class"].items()
        ):
            print(
                f"{class_name}: "
                f"accuracy={metrics['intended_class_accuracy']:.4%}, "
                f"target_probability="
                f"{metrics['mean_intended_class_probability']:.4f}"
            )

        save_condition_grid(
            outputs,
            OUTPUT_DIR / (
                name.lower().replace(" ", "_")
                + "_condition_grid.png"
            ),
            number_of_samples=VISUAL_SAMPLES,
        )

        all_results[name] = {
            "pairwise_pixel_and_geometry_metrics": pairwise_results,
            "classifier_metrics": (
                classifier_results["per_requested_class"]
            ),
            "classifier_prediction_change_rate": prediction_changes,
        }

    # --------------------------------------------------
    # Cross-checkpoint comparison
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("CONDITIONAL SENSITIVITY COMPARISON")
    print("=" * 65)

    for pair_name in (
        "circle_vs_square",
        "circle_vs_triangle",
        "square_vs_triangle",
    ):
        print(f"\n{pair_name}")

        for metric_name in (
            "mean_pixel_mae",
            "mean_binary_mask_iou",
            "mean_foreground_area_difference",
            "mean_changed_pixel_fraction",
        ):
            batch2_value = all_results["Batch 2"][
                "pairwise_pixel_and_geometry_metrics"
            ][pair_name][metric_name]

            batch21_value = all_results["Batch 2.1"][
                "pairwise_pixel_and_geometry_metrics"
            ][pair_name][metric_name]

            print(
                f"{metric_name}: "
                f"Batch 2={batch2_value:.6f}, "
                f"Batch 2.1={batch21_value:.6f}"
            )

    # --------------------------------------------------
    # Save machine-readable report
    # --------------------------------------------------

    report = {
        "experiment": "CGAN conditional sensitivity",
        "device": str(device),
        "classifier_checkpoint": str(CLASSIFIER_CHECKPOINT),
        "latent_seed": SEED,
        "samples_per_condition": SAMPLES,
        "class_names": list(CLASS_NAMES),
        "mask_threshold": MASK_THRESHOLD,
        "results": all_results,
    }

    report_path = OUTPUT_DIR / "conditional_sensitivity.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print(f"Report saved to: {report_path}")
    print("Conditional sensitivity experiment complete.")
    print("=" * 65)


if __name__ == "__main__":
    main()
