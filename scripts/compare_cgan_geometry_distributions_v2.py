from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import ks_2samp, wasserstein_distance

from src.data.cgan_dataset import CGANShapeDataset
from src.evaluation.cgan_evaluator import CGANEvaluator
from src.models.cgan_generator import CGANGenerator


CHECKPOINTS = {
    "Batch 2": Path("checkpoints/cgan_shapes_phase3_batch2.pt"),
    "Batch 2.1": Path("checkpoints/cgan_shapes_phase3_batch2_1.pt"),
}
OUTPUT_DIR = Path("evaluation_results/geometry_distribution_comparison_v2")
CLASS_NAMES = ("circle", "square", "triangle")
FEATURE_NAMES = (
    "foreground_area_ratio",
    "bounding_box_aspect_ratio",
    "compactness",
)

SAMPLES_PER_CLASS = 500
TRAINING_SAMPLES_PER_CLASS = 1000
IMAGE_SIZE = 64
DATASET_SEED = 42
LATENT_SEED = 42
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 2026
BATCH_SIZE = 64
EPSILON = 1e-10


def load_generator(checkpoint_path: Path, device: torch.device) -> CGANGenerator:
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    state = checkpoint["generator_state_dict"]
    embedding_dim = int(state["label_embedding.weight"].shape[1])
    num_classes = int(state["label_embedding.weight"].shape[0])
    noise_dim = checkpoint.get("noise_dim")
    if noise_dim is None:
        noise_dim = state["project.0.weight"].shape[1] - embedding_dim

    generator = CGANGenerator(
        latent_dim=int(noise_dim),
        num_classes=num_classes,
        embedding_dim=embedding_dim,
    )
    generator.load_state_dict(state)
    generator.to(device).eval()
    return generator


def create_fixed_noise(latent_dim: int, samples: int, seed: int) -> torch.Tensor:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(len(CLASS_NAMES) * samples, latent_dim, generator=rng)


@torch.inference_mode()
def generate_class_samples(
    generator: CGANGenerator,
    class_index: int,
    noise: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    outputs = []
    for start in range(0, len(noise), BATCH_SIZE):
        batch_noise = noise[start : start + BATCH_SIZE].to(device)
        labels = torch.full(
            (len(batch_noise),), class_index, dtype=torch.long, device=device
        )
        outputs.append(generator(batch_noise, labels).cpu())
    return torch.cat(outputs, dim=0)


def extract_features(images: torch.Tensor) -> np.ndarray:
    rows = []
    for image in images:
        metrics = CGANEvaluator._get_shape_metrics(image.unsqueeze(0))
        rows.append([metrics[name] for name in FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64)


def extract_real_features(dataset: CGANShapeDataset) -> dict[str, np.ndarray]:
    return {
        class_name: extract_features(
            dataset.images[dataset.labels == class_index][:SAMPLES_PER_CLASS]
        )
        for class_index, class_name in enumerate(CLASS_NAMES)
    }


def bootstrap_mean_difference(
    real: np.ndarray,
    generated: np.ndarray,
    rng: np.random.Generator,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, float]:
    """Independent-sample percentile bootstrap CI for generated minus real mean."""
    real = np.asarray(real, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    differences = np.empty(replicates, dtype=np.float64)

    for index in range(replicates):
        real_sample = rng.choice(real, size=len(real), replace=True)
        generated_sample = rng.choice(generated, size=len(generated), replace=True)
        differences[index] = generated_sample.mean() - real_sample.mean()

    lower, upper = np.quantile(differences, [0.025, 0.975])
    return {
        "lower_95": float(lower),
        "upper_95": float(upper),
        "replicates": int(replicates),
    }


def summarize_feature(
    real: np.ndarray,
    generated: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    real = np.asarray(real, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)

    real_mean = float(real.mean())
    generated_mean = float(generated.mean())
    real_std = float(real.std(ddof=0))
    generated_std = float(generated.std(ddof=0))
    pooled_std = float(np.sqrt((real_std**2 + generated_std**2) / 2.0))

    if real_std <= EPSILON:
        std_ratio = None
        std_ratio_note = "Undefined because real-data standard deviation is approximately zero."
    else:
        std_ratio = float(generated_std / real_std)
        std_ratio_note = None

    if pooled_std <= EPSILON:
        standardized_difference = (
            0.0 if abs(generated_mean - real_mean) <= EPSILON else None
        )
    else:
        standardized_difference = float(
            (generated_mean - real_mean) / pooled_std
        )

    ks = ks_2samp(real, generated, alternative="two-sided", method="auto")
    return {
        "real_mean": real_mean,
        "generated_mean": generated_mean,
        "real_std": real_std,
        "generated_std": generated_std,
        "absolute_mean_difference": abs(generated_mean - real_mean),
        "standardized_mean_difference": standardized_difference,
        "std_ratio": std_ratio,
        "std_ratio_note": std_ratio_note,
        "wasserstein_distance": float(wasserstein_distance(real, generated)),
        "ks_statistic": float(ks.statistic),
        "ks_p_value": float(ks.pvalue),
        "mean_difference_bootstrap_95_ci": bootstrap_mean_difference(
            real, generated, rng
        ),
    }


def calculate_nearest_centroid_consistency(
    generated_features: np.ndarray,
    real_features: dict[str, np.ndarray],
) -> dict[str, float]:
    centroids = np.stack([real_features[name].mean(axis=0) for name in CLASS_NAMES])
    scales = np.stack(
        [real_features[name].std(axis=0) for name in CLASS_NAMES]
    ).mean(axis=0)
    scales = np.maximum(scales, 1e-6)

    distances = np.linalg.norm(
        (generated_features[:, None, :] - centroids[None, :, :])
        / scales[None, None, :],
        axis=2,
    )
    predictions = distances.argmin(axis=1)
    return {
        CLASS_NAMES[index]: float((predictions == index).mean())
        for index in range(len(CLASS_NAMES))
    }


def save_distribution_plots(
    real_features: dict[str, np.ndarray],
    generated_features: dict[str, np.ndarray],
    checkpoint_name: str,
) -> None:
    output_dir = OUTPUT_DIR / checkpoint_name.lower().replace(" ", "_")
    output_dir.mkdir(parents=True, exist_ok=True)

    for class_name in CLASS_NAMES:
        figure, axes = plt.subplots(1, 3, figsize=(15, 4))
        for index, feature_name in enumerate(FEATURE_NAMES):
            axes[index].hist(
                real_features[class_name][:, index],
                bins=30, alpha=0.6, density=True, label="Real"
            )
            axes[index].hist(
                generated_features[class_name][:, index],
                bins=30, alpha=0.6, density=True, label="Generated"
            )
            axes[index].set_title(feature_name)
            axes[index].set_ylabel("Density")
            axes[index].legend()

        figure.suptitle(
            f"{checkpoint_name}: {class_name.capitalize()} Geometric Distributions"
        )
        figure.tight_layout()
        path = output_dir / f"{class_name}_distributions.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        print(f"Saved plot: {path}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 68)
    print("REAL VS GENERATED GEOMETRY DISTRIBUTION COMPARISON V2")
    print("=" * 68)
    print(f"Device: {device}")
    print(f"Samples per class: {SAMPLES_PER_CLASS}")

    dataset = CGANShapeDataset(
        num_samples_per_class=TRAINING_SAMPLES_PER_CLASS,
        image_size=IMAGE_SIZE,
        seed=DATASET_SEED,
    )
    real_features = extract_real_features(dataset)

    first_checkpoint = torch.load(
        next(iter(CHECKPOINTS.values())), map_location="cpu", weights_only=True
    )
    noise_dim = first_checkpoint.get("noise_dim")
    if noise_dim is None:
        state = first_checkpoint["generator_state_dict"]
        embedding_dim = state["label_embedding.weight"].shape[1]
        noise_dim = state["project.0.weight"].shape[1] - embedding_dim
    latent_dim = int(noise_dim)
    fixed_noise = create_fixed_noise(latent_dim, SAMPLES_PER_CLASS, LATENT_SEED)

    results: dict[str, Any] = {}
    for checkpoint_name, checkpoint_path in CHECKPOINTS.items():
        print(f"\nEvaluating {checkpoint_name}")
        generator = load_generator(checkpoint_path, device)
        checkpoint_results = {}
        generated_feature_sets = {}

        for class_index, class_name in enumerate(CLASS_NAMES):
            start = class_index * SAMPLES_PER_CLASS
            class_noise = fixed_noise[start : start + SAMPLES_PER_CLASS]
            images = generate_class_samples(
                generator, class_index, class_noise, device
            )
            generated = extract_features(images)
            generated_feature_sets[class_name] = generated

            # Independent deterministic bootstrap stream for each model/class.
            rng = np.random.default_rng(
                BOOTSTRAP_SEED + class_index
                + (0 if checkpoint_name == "Batch 2" else 1000)
            )
            feature_results = {}
            for feature_index, feature_name in enumerate(FEATURE_NAMES):
                metric = summarize_feature(
                    real_features[class_name][:, feature_index],
                    generated[:, feature_index],
                    rng,
                )
                feature_results[feature_name] = metric
                print(
                    f"{class_name} / {feature_name}: "
                    f"W1={metric['wasserstein_distance']:.5f}, "
                    f"KS={metric['ks_statistic']:.4f}, "
                    f"mean_delta={metric['absolute_mean_difference']:.5f}, "
                    f"std_ratio={metric['std_ratio']}"
                )

            consistency = calculate_nearest_centroid_consistency(
                generated, real_features
            )
            checkpoint_results[class_name] = {
                "distribution_metrics": feature_results,
                "nearest_real_class_centroid_consistency": consistency,
            }
            print(
                f"Nearest-centroid diagonal consistency: "
                f"{consistency[class_name]:.4f}"
            )

        save_distribution_plots(
            real_features, generated_feature_sets, checkpoint_name
        )
        results[checkpoint_name] = checkpoint_results
        del generator

    report = {
        "experiment": "Real versus generated geometric distributions, version 2",
        "device": str(device),
        "dataset_seed": DATASET_SEED,
        "latent_seed": LATENT_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "samples_per_class": SAMPLES_PER_CLASS,
        "image_size": IMAGE_SIZE,
        "features": list(FEATURE_NAMES),
        "notes": [
            "std_ratio is null when real-data standard deviation is approximately zero.",
            "KS p-values are descriptive and are not corrected for multiple comparisons.",
            "Bootstrap intervals estimate uncertainty in the difference of independent sample means.",
            "Nearest-centroid consistency is a geometric heuristic, not classifier accuracy.",
        ],
        "results": results,
    }
    report_path = OUTPUT_DIR / "geometry_distribution_report_v2.json"
    report_path.write_text(json.dumps(report, indent=4), encoding="utf-8")
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
