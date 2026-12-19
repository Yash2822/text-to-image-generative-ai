
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.cgan_dataset import CGANShapeDataset
from src.evaluation.cgan_evaluator import CGANEvaluator
from src.models.cgan_generator import CGANGenerator


# --------------------------------------------------
# Configuration
# --------------------------------------------------

CHECKPOINTS = {
    "Batch 2": Path("checkpoints/cgan_shapes_phase3_batch2.pt"),
    "Batch 2.1": Path("checkpoints/cgan_shapes_phase3_batch2_1.pt"),
}

OUTPUT_DIR = Path(
    "evaluation_results/geometry_distribution_comparison"
)

CLASS_NAMES = ("circle", "square", "triangle")

SAMPLES_PER_CLASS = 500
TRAINING_SAMPLES_PER_CLASS = 1000
IMAGE_SIZE = 64
DATASET_SEED = 42
LATENT_SEED = 42
BATCH_SIZE = 64

FEATURE_NAMES = (
    "foreground_area_ratio",
    "bounding_box_aspect_ratio",
    "compactness",
)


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

    return generator


# --------------------------------------------------
# Fixed latent vectors
# --------------------------------------------------

def create_fixed_noise(
    latent_dim: int,
    samples: int,
    seed: int,
) -> torch.Tensor:

    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)

    return torch.randn(
        len(CLASS_NAMES) * samples,
        latent_dim,
        generator=rng,
        device="cpu",
    )


# --------------------------------------------------
# Generate images
# --------------------------------------------------

@torch.inference_mode()
def generate_class_samples(
    generator: CGANGenerator,
    class_index: int,
    noise: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:

    outputs = []

    for start in range(0, len(noise), BATCH_SIZE):
        batch_noise = noise[start:start + BATCH_SIZE].to(device)

        labels = torch.full(
            (len(batch_noise),),
            class_index,
            dtype=torch.long,
            device=device,
        )

        images = generator(batch_noise, labels)
        outputs.append(images.cpu())

    return torch.cat(outputs, dim=0)


# --------------------------------------------------
# Extract sample-level geometry
# --------------------------------------------------

def extract_features(
    images: torch.Tensor,
) -> np.ndarray:

    rows = []

    for image in images:
        metrics = CGANEvaluator._get_shape_metrics(
            image.unsqueeze(0)
        )

        rows.append([
            metrics[name] for name in FEATURE_NAMES
        ])

    return np.asarray(rows, dtype=np.float64)


def extract_real_features(
    dataset: CGANShapeDataset,
) -> dict[str, np.ndarray]:

    real_features = {}

    for class_index, class_name in enumerate(CLASS_NAMES):
        images = dataset.images[
            dataset.labels == class_index
        ][:SAMPLES_PER_CLASS]

        real_features[class_name] = extract_features(images)

    return real_features


# --------------------------------------------------
# Distribution metrics
# --------------------------------------------------

def summarize_distribution(
    real: np.ndarray,
    generated: np.ndarray,
) -> dict:

    real_mean = real.mean(axis=0)
    generated_mean = generated.mean(axis=0)

    real_std = real.std(axis=0)
    generated_std = generated.std(axis=0)

    # Standardized mean difference.
    pooled_std = np.sqrt(
        (real_std ** 2 + generated_std ** 2) / 2.0
    )

    standardized_mean_difference = (
        generated_mean - real_mean
    ) / np.maximum(pooled_std, 1e-8)

    results = {}

    for index, name in enumerate(FEATURE_NAMES):
        results[name] = {
            "real_mean": float(real_mean[index]),
            "generated_mean": float(generated_mean[index]),
            "real_std": float(real_std[index]),
            "generated_std": float(generated_std[index]),
            "absolute_mean_difference": float(
                abs(generated_mean[index] - real_mean[index])
            ),
            "standardized_mean_difference": float(
                standardized_mean_difference[index]
            ),
            "std_ratio": float(
                generated_std[index] / max(real_std[index], 1e-8)
            ),
        }

    return results


def calculate_nearest_centroid_consistency(
    generated_features: np.ndarray,
    real_features: dict[str, np.ndarray],
) -> dict:

    centroids = np.stack([
        real_features[name].mean(axis=0)
        for name in CLASS_NAMES
    ])

    scales = np.stack([
        real_features[name].std(axis=0)
        for name in CLASS_NAMES
    ]).mean(axis=0)

    scales = np.maximum(scales, 1e-6)

    distances = np.linalg.norm(
        (
            generated_features[:, None, :]
            - centroids[None, :, :]
        ) / scales[None, None, :],
        axis=2,
    )

    predictions = distances.argmin(axis=1)

    return {
        CLASS_NAMES[index]: float(
            (predictions == index).mean()
        )
        for index in range(len(CLASS_NAMES))
    }


# --------------------------------------------------
# Plot distributions
# --------------------------------------------------

def save_distribution_plots(
    real_features: dict[str, np.ndarray],
    generated_features: dict,
    checkpoint_name: str,
) -> None:

    for class_name in CLASS_NAMES:

        figure, axes = plt.subplots(
            1,
            3,
            figsize=(15, 4),
        )

        for index, feature_name in enumerate(FEATURE_NAMES):

            axes[index].hist(
                real_features[class_name][:, index],
                bins=30,
                alpha=0.6,
                density=True,
                label="Real",
            )

            axes[index].hist(
                generated_features[class_name][:, index],
                bins=30,
                alpha=0.6,
                density=True,
                label="Generated",
            )

            axes[index].set_title(feature_name)
            axes[index].set_ylabel("Density")
            axes[index].legend()

        figure.suptitle(
            f"{checkpoint_name}: {class_name.capitalize()} "
            "Geometric Distributions"
        )

        figure.tight_layout()

        output_path = (
            OUTPUT_DIR
            / f"{checkpoint_name.lower().replace(' ', '_')}"
            / f"{class_name}_distributions.png"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        figure.savefig(output_path, dpi=180)
        plt.close(figure)

        print(f"Saved plot: {output_path}")


# --------------------------------------------------
# Main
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
    print("REAL VS GENERATED GEOMETRY DISTRIBUTION COMPARISON")
    print("=" * 65)

    print(f"Device: {device}")
    print(f"Samples per class: {SAMPLES_PER_CLASS}")

    # Real reference dataset.
    dataset = CGANShapeDataset(
        num_samples_per_class=TRAINING_SAMPLES_PER_CLASS,
        image_size=IMAGE_SIZE,
        seed=DATASET_SEED,
    )

    real_features = extract_real_features(dataset)

    # Shared latent vectors.
    first_checkpoint = torch.load(
        next(iter(CHECKPOINTS.values())),
        map_location="cpu",
        weights_only=True,
    )

    latent_dim = int(first_checkpoint["noise_dim"])

    fixed_noise = create_fixed_noise(
        latent_dim,
        SAMPLES_PER_CLASS,
        LATENT_SEED,
    )

    results = {}

    for checkpoint_name, checkpoint_path in CHECKPOINTS.items():

        print("\n" + "=" * 65)
        print(f"Evaluating {checkpoint_name}")
        print("=" * 65)

        generator = load_generator(
            checkpoint_path,
            device,
        )

        checkpoint_results = {}
        generated_feature_sets = {}

        for class_index, class_name in enumerate(CLASS_NAMES):

            start = class_index * SAMPLES_PER_CLASS
            end = start + SAMPLES_PER_CLASS

            class_noise = fixed_noise[start:end]

            generated_images = generate_class_samples(
                generator,
                class_index,
                class_noise,
                device,
            )

            generated_features = extract_features(
                generated_images
            )

            generated_feature_sets[class_name] = (
                generated_features
            )

            distribution = summarize_distribution(
                real_features[class_name],
                generated_features,
            )

            consistency = calculate_nearest_centroid_consistency(
                generated_features,
                real_features,
            )

            checkpoint_results[class_name] = {
                "distribution_metrics": distribution,
                "nearest_real_class_centroid_consistency": consistency,
            }

            print(f"\nClass: {class_name}")

            for feature_name in FEATURE_NAMES:
                metric = distribution[feature_name]

                print(
                    f"{feature_name}: "
                    f"real={metric['real_mean']:.4f}, "
                    f"generated={metric['generated_mean']:.4f}, "
                    f"standardized_difference="
                    f"{metric['standardized_mean_difference']:.4f}, "
                    f"std_ratio={metric['std_ratio']:.4f}"
                )

            print(
                "Nearest-centroid consistency: "
                f"{consistency[class_name]:.4f}"
            )

        save_distribution_plots(
            real_features,
            generated_feature_sets,
            checkpoint_name,
        )

        results[checkpoint_name] = checkpoint_results

    # --------------------------------------------------
    # Save report
    # --------------------------------------------------

    report = {
        "experiment": "Real versus generated geometric distributions",
        "device": str(device),
        "dataset_seed": DATASET_SEED,
        "latent_seed": LATENT_SEED,
        "samples_per_class": SAMPLES_PER_CLASS,
        "image_size": IMAGE_SIZE,
        "features": list(FEATURE_NAMES),
        "results": results,
    }

    report_path = OUTPUT_DIR / "geometry_distribution_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print(f"Report saved to: {report_path}")
    print("Geometry distribution comparison complete.")
    print("=" * 65)


if __name__ == "__main__":
    main()
