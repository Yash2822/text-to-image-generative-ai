
from __future__ import annotations

import json
from pathlib import Path

import torch

from src.data.cgan_dataset import CGANShapeDataset
from src.evaluation.cgan_evaluator import CGANEvaluator
from src.models.cgan_generator import CGANGenerator


def main() -> None:
    # --------------------------------------------------
    # Evaluation configuration
    # --------------------------------------------------

    checkpoint_path = Path(
        "checkpoints/cgan_shapes_phase3_batch2_1.pt"
    )

    dataset_seed = 42
    evaluation_seed = 42
    samples_per_class = 500
    image_size = 64
    training_samples_per_class = 1000

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    generator_state = checkpoint["generator_state_dict"]

    # Infer embedding dimension from checkpoint weights.
    embedding_dim = int(
        generator_state["label_embedding.weight"].shape[1]
    )

    noise_dim = int(checkpoint["noise_dim"])
    num_classes = int(checkpoint["num_classes"])

    generator = CGANGenerator(
        latent_dim=noise_dim,
        num_classes=num_classes,
        embedding_dim=embedding_dim,
    )

    generator.load_state_dict(generator_state)
    generator.to(device)
    generator.eval()

    # --------------------------------------------------
    # Reproducible evaluation dataset
    # --------------------------------------------------

    dataset = CGANShapeDataset(
        num_samples_per_class=training_samples_per_class,
        image_size=image_size,
        seed=dataset_seed,
    )

    evaluator = CGANEvaluator(
        generator=generator,
        device=device,
    )

    results = evaluator.evaluate_generator(
        dataset=dataset,
        samples_per_class=samples_per_class,
        seed=evaluation_seed,
    )

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("=== DETERMINISTIC CGAN EVALUATION ===")
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Generator embedding dimension: {embedding_dim}")
    print(f"Dataset seed: {dataset_seed}")
    print(f"Evaluation seed: {evaluation_seed}")
    print(f"Samples per class: {samples_per_class}")
    print(f"Image size: {image_size}x{image_size}")
    print()

    for class_name, metrics in results.items():
        print(f"Class: {class_name}")
        print()

        print("Pixel statistics")
        print(
            f"Real mean intensity: "
            f"{metrics['real_mean_pixel_intensity']:.4f}"
        )
        print(
            f"Generated mean intensity: "
            f"{metrics['generated_mean_pixel_intensity']:.4f}"
        )
        print(
            f"Mean intensity difference: "
            f"{metrics['mean_pixel_intensity_difference']:.4f}"
        )
        print(
            f"Real standard deviation: "
            f"{metrics['real_std_pixel_intensity']:.4f}"
        )
        print(
            f"Generated standard deviation: "
            f"{metrics['generated_std_pixel_intensity']:.4f}"
        )
        print(
            f"Standard deviation difference: "
            f"{metrics['std_pixel_intensity_difference']:.4f}"
        )

        print()
        print("Shape-aware metrics")

        for metric in (
            "foreground_area_ratio",
            "bounding_box_aspect_ratio",
            "compactness",
        ):
            print(
                f"Real {metric}: "
                f"{metrics[f'real_{metric}']:.4f}"
            )
            print(
                f"Generated {metric}: "
                f"{metrics[f'generated_{metric}']:.4f}"
            )
            print(
                f"{metric} difference: "
                f"{metrics[f'{metric}_difference']:.4f}"
            )

        print()
        print("Additional metrics")
        print(
            f"Geometry-based class consistency: "
            f"{metrics['geometry_based_class_consistency']:.4f}"
        )
        print(
            f"Generated pixel diversity: "
            f"{metrics['generated_pixel_diversity']:.4f}"
        )

        print()
        print("-" * 50)
        print()

    # --------------------------------------------------
    # Save machine-readable results
    # --------------------------------------------------

    output_dir = Path("evaluation_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / (
        f"{checkpoint_path.stem}_evaluation.json"
    )

    report = {
        "checkpoint": str(checkpoint_path),
        "device": device,
        "dataset_seed": dataset_seed,
        "evaluation_seed": evaluation_seed,
        "samples_per_class": samples_per_class,
        "training_samples_per_class": training_samples_per_class,
        "image_size": image_size,
        "noise_dim": noise_dim,
        "generator_embedding_dim": embedding_dim,
        "results": results,
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"Evaluation report saved to: {output_path}")


if __name__ == "__main__":
    main()
