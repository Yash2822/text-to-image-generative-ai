from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.cgan_generator import CGANGenerator


CHECKPOINTS = {
    "Batch 2": Path("checkpoints/cgan_shapes_phase3_batch2.pt"),
    "Batch 2.1": Path("checkpoints/cgan_shapes_phase3_batch2_1.pt"),
}
OUTPUT_DIR = Path("evaluation_results/cgan_diversity")
CLASS_NAMES = ("circle", "square", "triangle")
SAMPLES_PER_CLASS = 500
LATENT_SEED = 42
PAIR_SEED = 2026
NUM_RANDOM_PAIRS = 10000
BATCH_SIZE = 64
THRESHOLD = 0.5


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


def make_fixed_noise(latent_dim: int) -> torch.Tensor:
    rng = torch.Generator(device="cpu").manual_seed(LATENT_SEED)
    return torch.randn(len(CLASS_NAMES) * SAMPLES_PER_CLASS, latent_dim, generator=rng)


@torch.inference_mode()
def generate_samples(
    generator: CGANGenerator,
    class_index: int,
    noise: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    batches = []
    for start in range(0, len(noise), BATCH_SIZE):
        z = noise[start : start + BATCH_SIZE].to(device)
        labels = torch.full(
            (len(z),), class_index, dtype=torch.long, device=device
        )
        batches.append(generator(z, labels).cpu())
    return torch.cat(batches, dim=0)


def image_hashes(binary_images: np.ndarray) -> list[str]:
    return [
        hashlib.sha256(np.packbits(image.reshape(-1)).tobytes()).hexdigest()
        for image in binary_images
    ]


def sample_pair_indices(
    count: int, number_of_pairs: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    left = rng.integers(0, count, size=number_of_pairs)
    right = rng.integers(0, count, size=number_of_pairs)
    same = left == right
    while np.any(same):
        right[same] = rng.integers(0, count, size=int(same.sum()))
        same = left == right
    return left, right


def calculate_pairwise_metrics(
    binary_images: np.ndarray,
    seed: int,
) -> dict[str, float]:
    count = len(binary_images)
    left, right = sample_pair_indices(count, NUM_RANDOM_PAIRS, seed)
    a = binary_images[left].astype(bool)
    b = binary_images[right].astype(bool)

    pixel_mae = np.abs(
        binary_images[left].astype(np.float32)
        - binary_images[right].astype(np.float32)
    ).mean(axis=(1, 2, 3))

    intersection = np.logical_and(a, b).sum(axis=(1, 2, 3))
    union = np.logical_or(a, b).sum(axis=(1, 2, 3))
    iou = np.divide(
        intersection,
        union,
        out=np.ones_like(intersection, dtype=np.float64),
        where=union > 0,
    )

    hashes = image_hashes(binary_images)
    unique_count = len(set(hashes))
    return {
        "mean_pairwise_pixel_mae": float(pixel_mae.mean()),
        "median_pairwise_pixel_mae": float(np.median(pixel_mae)),
        "mean_pairwise_binary_mask_iou": float(iou.mean()),
        "unique_binary_masks": int(unique_count),
        "unique_mask_ratio": float(unique_count / count),
        "duplicate_sample_fraction": float(
            1.0 - unique_count / count
        ),
        "sampled_pairs": int(NUM_RANDOM_PAIRS),
    }


def summarize_class(
    images: torch.Tensor,
    class_index: int,
    checkpoint_name: str,
) -> tuple[dict[str, Any], np.ndarray]:
    binary = (images.numpy() >= THRESHOLD).astype(np.uint8)
    per_pixel_std = binary.astype(np.float32).std(axis=0)
    foreground_area = binary.mean(axis=(1, 2, 3))
    flattened = binary.reshape(len(binary), -1).astype(np.float32)

    # Covariance effective rank of flattened binary masks. This is a
    # descriptive diversity proxy, not a semantic quality metric.
    centered = flattened - flattened.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    eigenvalues = singular_values**2
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    if len(eigenvalues):
        probabilities = eigenvalues / eigenvalues.sum()
        effective_rank = float(np.exp(
            -(probabilities * np.log(probabilities)).sum()
        ))
    else:
        effective_rank = 0.0

    pairwise = calculate_pairwise_metrics(
        binary,
        PAIR_SEED + class_index
        + (0 if checkpoint_name == "Batch 2" else 1000),
    )
    metrics = {
        "class": CLASS_NAMES[class_index],
        "samples": int(len(images)),
        "threshold": THRESHOLD,
        "mean_foreground_area_ratio": float(foreground_area.mean()),
        "std_foreground_area_ratio": float(foreground_area.std()),
        "mean_per_pixel_standard_deviation": float(per_pixel_std.mean()),
        "fraction_of_pixels_that_vary": float(
            (per_pixel_std > 0).mean()
        ),
        "binary_mask_covariance_effective_rank": effective_rank,
        **pairwise,
        "interpretation_warning": (
            "Pixel and mask diversity can increase because of artifacts, "
            "position changes, or shape corruption. These metrics do not "
            "establish semantic validity or correct conditioning."
        ),
    }
    return metrics, binary


def save_sample_grid(binary: np.ndarray, path: Path, title: str) -> None:
    count = min(25, len(binary))
    figure, axes = plt.subplots(5, 5, figsize=(7, 7))
    for index, axis in enumerate(axes.flat):
        axis.imshow(binary[index, 0], cmap="gray", vmin=0, vmax=1)
        axis.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    first = torch.load(
        next(iter(CHECKPOINTS.values())),
        map_location="cpu",
        weights_only=True,
    )
    latent_dim = int(first["noise_dim"])
    fixed_noise = make_fixed_noise(latent_dim)

    report: dict[str, Any] = {
        "experiment": "Conditional CGAN within-class diversity",
        "device": str(device),
        "latent_seed": LATENT_SEED,
        "pair_seed": PAIR_SEED,
        "samples_per_class": SAMPLES_PER_CLASS,
        "random_pairs_per_class": NUM_RANDOM_PAIRS,
        "results": {},
        "notes": [
            "All checkpoints receive the same fixed latent vectors for each class.",
            "Images are binarized at the stated threshold for mask metrics.",
            "High diversity is not automatically good; artifacts can inflate it.",
            "This script does not measure semantic class accuracy.",
        ],
    }

    for checkpoint_name, checkpoint_path in CHECKPOINTS.items():
        print(f"\nEvaluating {checkpoint_name}")
        generator = load_generator(checkpoint_path, device)
        checkpoint_results = {}

        for class_index, class_name in enumerate(CLASS_NAMES):
            start = class_index * SAMPLES_PER_CLASS
            noise = fixed_noise[start : start + SAMPLES_PER_CLASS]
            images = generate_samples(generator, class_index, noise, device)
            metrics, binary = summarize_class(
                images, class_index, checkpoint_name
            )
            checkpoint_results[class_name] = metrics

            grid_path = OUTPUT_DIR / (
                f"{checkpoint_name.lower().replace(' ', '_')}_"
                f"{class_name}_samples.png"
            )
            save_sample_grid(
                binary, grid_path, f"{checkpoint_name}: {class_name}"
            )
            print(
                f"{class_name}: "
                f"unique={metrics['unique_mask_ratio']:.3f}, "
                f"pairwise_MAE={metrics['mean_pairwise_pixel_mae']:.4f}, "
                f"mean_IoU={metrics['mean_pairwise_binary_mask_iou']:.4f}, "
                f"pixel_std={metrics['mean_per_pixel_standard_deviation']:.4f}, "
                f"effective_rank={metrics['binary_mask_covariance_effective_rank']:.2f}"
            )

        report["results"][checkpoint_name] = checkpoint_results
        del generator

    report_path = OUTPUT_DIR / "cgan_diversity_report.json"
    report_path.write_text(json.dumps(report, indent=4), encoding="utf-8")
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
