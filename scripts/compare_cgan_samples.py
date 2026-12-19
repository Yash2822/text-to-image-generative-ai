
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from src.models.cgan_generator import CGANGenerator


CHECKPOINTS = {
    "Batch 2": Path("checkpoints/cgan_shapes_phase3_batch2.pt"),
    "Batch 2.1": Path("checkpoints/cgan_shapes_phase3_batch2_1.pt"),
}

CLASS_NAMES = {
    0: "circle",
    1: "square",
    2: "triangle",
}


def load_generator(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[CGANGenerator, dict]:
    """Load a generator and infer its architecture from checkpoint weights."""

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if "generator_state_dict" not in checkpoint:
        raise KeyError(
            f"{checkpoint_path} does not contain generator_state_dict"
        )

    state = checkpoint["generator_state_dict"]

    embedding_dim = state["label_embedding.weight"].shape[1]
    num_classes = state["label_embedding.weight"].shape[0]
    noise_dim = checkpoint.get("noise_dim")

    if noise_dim is None:
        noise_dim = (
            state["project.0.weight"].shape[1] - embedding_dim
        )

    generator = CGANGenerator(
        latent_dim=int(noise_dim),
        num_classes=int(num_classes),
        embedding_dim=int(embedding_dim),
    )

    generator.load_state_dict(state)
    generator.to(device)
    generator.eval()

    print(f"\nLoaded: {checkpoint_path}")
    print(f"  Noise dimension: {noise_dim}")
    print(f"  Embedding dimension: {embedding_dim}")
    print(f"  Number of classes: {num_classes}")

    return generator, checkpoint


@torch.inference_mode()
def generate_samples(
    generator: CGANGenerator,
    noise: torch.Tensor,
    class_index: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate images using fixed noise and a specified class label."""

    labels = torch.full(
        (noise.shape[0],),
        class_index,
        dtype=torch.long,
        device=device,
    )

    images = generator(
        noise.to(device),
        labels,
    )

    return images.detach().cpu()


def create_grid(
    batch2_images: torch.Tensor,
    batch21_images: torch.Tensor,
    class_name: str,
    output_path: Path,
    columns: int = 5,
) -> None:
    """Create a side-by-side grid with matching latent samples."""

    images_per_checkpoint = batch2_images.shape[0]
    rows = (images_per_checkpoint + columns - 1) // columns

    tile_size = batch2_images.shape[-1]
    gap = 8
    margin = 16
    title_height = 36

    panel_width = columns * tile_size + (columns - 1) * gap
    panel_height = rows * tile_size + (rows - 1) * gap

    canvas_width = (
        margin * 2
        + panel_width * 2
        + gap * 2
    )

    canvas_height = (
        margin * 2
        + title_height
        + panel_height
    )

    canvas = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        color=(35, 35, 35),
    )

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text(
        (margin, margin),
        f"Batch 2 | {class_name}",
        fill="white",
        font=font,
    )

    second_panel_x = margin + panel_width + gap * 2

    draw.text(
        (second_panel_x, margin),
        f"Batch 2.1 | {class_name}",
        fill="white",
        font=font,
    )

    grid_start_y = margin + title_height

    for index in range(images_per_checkpoint):
        row = index // columns
        col = index % columns

        y = grid_start_y + row * (tile_size + gap)

        x_batch2 = margin + col * (tile_size + gap)
        x_batch21 = second_panel_x + col * (tile_size + gap)

        image2 = (
            batch2_images[index, 0]
            .clamp(0, 1)
            .mul(255)
            .byte()
            .numpy()
        )

        image21 = (
            batch21_images[index, 0]
            .clamp(0, 1)
            .mul(255)
            .byte()
            .numpy()
        )

        pil_image2 = Image.fromarray(image2, mode="L").convert("RGB")
        pil_image21 = Image.fromarray(image21, mode="L").convert("RGB")

        canvas.paste(pil_image2, (x_batch2, y))
        canvas.paste(pil_image21, (x_batch21, y))

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    canvas.save(output_path)

    print(f"Saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare CGAN checkpoint samples using identical latent vectors."
    )

    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=25,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation_results/paired_visuals"),
    )

    args = parser.parse_args()

    if args.samples_per_class <= 0:
        raise ValueError("samples-per-class must be positive")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=== PAIRED CGAN VISUAL COMPARISON ===")
    print(f"Device: {device}")
    print(f"Samples per class: {args.samples_per_class}")
    print(f"Latent seed: {args.seed}")

    generators = {}

    for name, path in CHECKPOINTS.items():
        generators[name], _ = load_generator(path, device)

    generator2 = generators["Batch 2"]
    generator21 = generators["Batch 2.1"]

    if generator2.latent_dim != generator21.latent_dim:
        raise ValueError("Checkpoint latent dimensions do not match")

    if generator2.num_classes != generator21.num_classes:
        raise ValueError("Checkpoint class counts do not match")

    if generator2.num_classes != len(CLASS_NAMES):
        raise ValueError("Unexpected number of classes")

    # Generate one fixed latent batch per class.
    # The exact same noise tensor is passed to both generators.
    rng = torch.Generator(device="cpu")
    rng.manual_seed(args.seed)

    for class_index, class_name in CLASS_NAMES.items():

        noise = torch.randn(
            args.samples_per_class,
            generator2.latent_dim,
            generator=rng,
            device="cpu",
        )

        samples2 = generate_samples(
            generator2,
            noise,
            class_index,
            device,
        )

        samples21 = generate_samples(
            generator21,
            noise,
            class_index,
            device,
        )

        output_path = (
            args.output_dir
            / f"{class_name}_comparison.png"
        )

        create_grid(
            batch2_images=samples2,
            batch21_images=samples21,
            class_name=class_name,
            output_path=output_path,
        )

    print("\n=== COMPARISON COMPLETE ===")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
