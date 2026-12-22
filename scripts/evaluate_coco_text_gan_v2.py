from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from src.models.coco_text_gan_v2 import COCOTextGANGeneratorV2
from src.text.clip_alignment_encoder import CLIPAlignmentEncoder

DEFAULT_PROMPTS = (
    "A black motorcycle parked in front of a garage.",
    "An office cubicle with four different types of computers.",
    "A small white toilet in a cramped bathroom.",
    "A brown dog running through green grass.",
    "A red bus driving along a city street.",
    "A group of people flying kites on a beach.",
    "A passenger airplane taking off from an airport runway.",
    "A bowl of fresh fruit on a kitchen table.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a controlled prompt comparison from a COCO Text-GAN V2 EMA checkpoint."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation_results/coco_text_gan_v2"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--samples-per-prompt", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--prompt", action="append", dest="prompts")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def save_prompt_grid(
    images: torch.Tensor,
    prompts: list[str],
    samples_per_prompt: int,
    output_path: Path,
) -> None:
    images = images.detach().to(device="cpu", dtype=torch.float32).clamp(0, 1)
    tile = images.shape[-1]
    margin, gap, title_h, label_h = 16, 10, 28, 30
    columns = samples_per_prompt
    rows = len(prompts)
    canvas = Image.new(
        "RGB",
        (margin * 2 + columns * tile + (columns - 1) * gap,
         margin * 2 + rows * (title_h + label_h + tile) + (rows - 1) * gap),
        (245, 245, 245),
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    y = margin
    for prompt_index, prompt in enumerate(prompts):
        draw.text((margin, y), f"Prompt {prompt_index + 1}: {prompt[:150]}", fill=(25, 25, 25), font=font)
        y += title_h
        for sample_index in range(samples_per_prompt):
            image_index = prompt_index * samples_per_prompt + sample_index
            draw.text(
                (margin + sample_index * (tile + gap), y),
                f"Seed {sample_index + 1}",
                fill=(60, 60, 60),
                font=font,
            )
        y += label_h
        for sample_index in range(samples_per_prompt):
            image_index = prompt_index * samples_per_prompt + sample_index
            array = (
                images[image_index].mul(255).round().to(torch.uint8)
                .permute(1, 2, 0).contiguous().numpy()
            )
            canvas.paste(
                Image.fromarray(array, mode="RGB"),
                (margin + sample_index * (tile + gap), y),
            )
        y += tile + gap
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)


def main() -> None:
    args = parse_args()
    if args.samples_per_prompt <= 0:
        raise ValueError("samples-per-prompt must be positive")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    device = resolve_device(args.device)
    from src.text.tokenizer import CLIPTextTokenizer
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") != 1:
        raise ValueError("unsupported COCO Text-GAN V2 checkpoint format")
    signature = checkpoint["signature"]
    architecture = checkpoint["architecture"]
    image_size = int(signature["image_size"])
    latent_dim = int(signature["latent_dim"])
    text_dim = int(signature["text_embedding_dim"])
    base_channels = int(signature["base_channels"])
    model_name = str(signature["text_model_name"])

    generator = COCOTextGANGeneratorV2(
        latent_dim=latent_dim,
        text_embedding_dim=text_dim,
        image_size=image_size,
        base_channels=base_channels,
        use_attention=(architecture == "attention"),
    ).to(device)
    generator.load_state_dict(checkpoint["ema_generator_state_dict"])
    generator.eval()
    for parameter in generator.parameters():
        parameter.requires_grad_(False)

    tokenizer = CLIPTextTokenizer(model_name=model_name, max_length=77)
    clip = CLIPAlignmentEncoder(model_name=model_name, device=device)
    prompts = list(args.prompts) if args.prompts else list(DEFAULT_PROMPTS)
    tokenized = tokenizer.tokenize(prompts)
    text_features = clip.encode_text(tokenized).to(device)

    noise_generator = torch.Generator(device="cpu")
    noise_generator.manual_seed(args.seed)
    base_noise = torch.randn(args.samples_per_prompt, latent_dim, generator=noise_generator)
    noise = base_noise.repeat(len(prompts), 1).to(device)
    repeated_text = text_features.repeat_interleave(args.samples_per_prompt, dim=0)

    with torch.inference_mode():
        generated = generator(noise, repeated_text)
        image_features = clip.encode_images(generated, track_input_grad=False)
        cosine = (image_features * repeated_text).sum(dim=-1).view(
            len(prompts), args.samples_per_prompt
        )

    grid_path = args.output_dir / "prompt_comparison.png"
    save_prompt_grid(generated, prompts, args.samples_per_prompt, grid_path)

    report = {
        "checkpoint": str(args.checkpoint),
        "architecture": architecture,
        "step": checkpoint["global_step"],
        "seed": args.seed,
        "samples_per_prompt": args.samples_per_prompt,
        "metric_note": (
            "CLIP cosine is a semantic alignment proxy, not a measure of image realism. "
            "Inspect generated images directly."
        ),
        "prompts": [
            {
                "prompt": prompt,
                "mean_clip_cosine": float(cosine[index].mean().item()),
                "sample_clip_cosines": [float(x) for x in cosine[index].tolist()],
                "mean_pairwise_image_clip_cosine": (
                    float(
                        (
                            F.normalize(
                                image_features[index * args.samples_per_prompt:(index + 1) * args.samples_per_prompt],
                                dim=-1,
                            )
                            @ F.normalize(
                                image_features[index * args.samples_per_prompt:(index + 1) * args.samples_per_prompt],
                                dim=-1,
                            ).T
                        )[~torch.eye(args.samples_per_prompt, dtype=torch.bool, device=device)].mean().item()
                    )
                    if args.samples_per_prompt > 1 else None
                ),
                "mean_pairwise_pixel_rms_distance": (
                    float(
                        torch.pdist(
                            generated[index * args.samples_per_prompt:(index + 1) * args.samples_per_prompt]
                            .flatten(start_dim=1),
                            p=2,
                        ).mean().item()
                        / (generated.shape[1] * generated.shape[2] * generated.shape[3]) ** 0.5
                    )
                    if args.samples_per_prompt > 1 else None
                ),
            }
            for index, prompt in enumerate(prompts)
        ],
        "grid": str(grid_path),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== COCO TEXT-GAN V2 EVALUATION ===")
    print(f"Architecture: {architecture}")
    print(f"Checkpoint step: {checkpoint['global_step']}")
    for item in report["prompts"]:
        print(f"CLIP cosine {item['mean_clip_cosine']:.4f} | {item['prompt']}")
    print(f"Grid: {grid_path.resolve()}")
    print(f"Report: {report_path.resolve()}")


if __name__ == "__main__":
    main()
