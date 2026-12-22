from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from src.models.coco_text_gan_v2 import COCOTextGANGeneratorV2


_REQUIRED_SIGNATURE_FIELDS = (
    "architecture",
    "latent_dim",
    "text_embedding_dim",
    "image_size",
    "base_channels",
    "text_model_name",
    "max_caption_length",
)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def load_generator_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[COCOTextGANGeneratorV2, dict[str, Any], int]:
    """Load a trusted COCO Text-GAN V2 checkpoint and its EMA generator."""
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Training checkpoints contain Python/NumPy RNG state. Only load checkpoints
    # produced by this project or another trusted source.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported COCO Text-GAN checkpoint format")
    signature = checkpoint.get("signature")
    if not isinstance(signature, dict):
        raise ValueError("Checkpoint is missing its model signature")

    missing = [key for key in _REQUIRED_SIGNATURE_FIELDS if key not in signature]
    if missing:
        raise ValueError(f"Checkpoint signature is missing: {', '.join(missing)}")

    architecture = signature["architecture"]
    if architecture not in {"baseline", "attention"}:
        raise ValueError(f"Unsupported checkpoint architecture: {architecture!r}")
    if checkpoint.get("architecture") != architecture:
        raise ValueError("Checkpoint architecture and model signature do not match")

    text_model_name = signature["text_model_name"]
    if not isinstance(text_model_name, str) or not text_model_name.strip():
        raise ValueError("Checkpoint text_model_name must be a non-empty string")

    state_dict = checkpoint.get("ema_generator_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint does not contain an EMA generator state dict")

    generator = COCOTextGANGeneratorV2(
        latent_dim=int(signature["latent_dim"]),
        text_embedding_dim=int(signature["text_embedding_dim"]),
        image_size=int(signature["image_size"]),
        base_channels=int(signature["base_channels"]),
        use_attention=(architecture == "attention"),
    ).to(device)
    generator.load_state_dict(state_dict, strict=True)
    generator.eval()
    generator.requires_grad_(False)

    global_step = checkpoint.get("global_step", 0)
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        raise ValueError("Checkpoint global_step must be a non-negative integer")

    return generator, signature, global_step


def encode_prompts(
    prompts: list[str],
    *,
    model_name: str,
    max_length: int,
    expected_projection_dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Tokenize prompts and create normalized projected CLIP text embeddings."""
    from transformers import CLIPTextModelWithProjection

    from src.text.tokenizer import CLIPTextTokenizer

    tokenizer = CLIPTextTokenizer(model_name=model_name, max_length=max_length)
    tokenized = tokenizer.tokenize(prompts)
    text_model = CLIPTextModelWithProjection.from_pretrained(model_name).to(device).eval()
    text_model.requires_grad_(False)

    with torch.inference_mode():
        outputs = text_model(
            input_ids=tokenized.input_ids.to(device=device, dtype=torch.long),
            attention_mask=tokenized.attention_mask.to(device=device, dtype=torch.long),
        )
        features = outputs.text_embeds.float()

    if features.ndim != 2 or features.shape != (len(prompts), expected_projection_dim):
        raise RuntimeError(
            "CLIP projection shape does not match the checkpoint: "
            f"got {tuple(features.shape)}, expected {(len(prompts), expected_projection_dim)}"
        )
    if not bool(torch.isfinite(features).all().item()):
        raise FloatingPointError("CLIP text embeddings contain non-finite values")

    return F.normalize(features, p=2, dim=-1)


@torch.inference_mode()
def generate_images(
    generator: COCOTextGANGeneratorV2,
    text_features: torch.Tensor,
    prompts: list[str],
    *,
    samples_per_prompt: int,
    seed: int,
    output_dir: str | Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    if not prompts or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("prompts must contain non-empty strings")
    if (
        isinstance(samples_per_prompt, bool)
        or not isinstance(samples_per_prompt, int)
        or samples_per_prompt <= 0
    ):
        raise ValueError("samples_per_prompt must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if text_features.shape != (len(prompts), generator.text_embedding_dim):
        raise ValueError("text feature shape does not match prompt count and generator")
    if not bool(torch.isfinite(text_features).all().item()):
        raise ValueError("text_features contain non-finite values")

    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=False)

    expanded_features = text_features.to(device).repeat_interleave(samples_per_prompt, dim=0)
    noise_generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(
        len(prompts) * samples_per_prompt,
        generator.latent_dim,
        generator=noise_generator,
        device="cpu",
    ).to(device)

    generated = generator(noise, expanded_features).detach().to("cpu", dtype=torch.float32)
    if generated.ndim != 4 or generated.shape[1] != 3:
        raise RuntimeError(f"Generator returned an invalid image tensor: {tuple(generated.shape)}")
    if not bool(torch.isfinite(generated).all().item()):
        raise FloatingPointError("Generated images contain non-finite values")

    records: list[dict[str, Any]] = []
    for prompt_index, prompt in enumerate(prompts):
        for sample_index in range(samples_per_prompt):
            image_index = prompt_index * samples_per_prompt + sample_index
            array = (
                generated[image_index]
                .clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .to(torch.uint8)
                .permute(1, 2, 0)
                .contiguous()
                .numpy()
            )
            filename = f"prompt_{prompt_index + 1:02d}_sample_{sample_index + 1:02d}.png"
            Image.fromarray(array, mode="RGB").save(output_dir / filename, format="PNG")
            records.append(
                {
                    "prompt": prompt,
                    "prompt_index": prompt_index,
                    "sample_index": sample_index,
                    "file": filename,
                }
            )

    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate images from user captions with a trained COCO Text-GAN V2 checkpoint."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--prompt",
        action="append",
        required=True,
        help="Caption to generate. Repeat this option to provide multiple captions.",
    )
    parser.add_argument("--samples-per-prompt", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    prompts = [prompt.strip() for prompt in args.prompt]
    if any(not prompt for prompt in prompts):
        raise ValueError("Every --prompt value must contain non-whitespace text")
    if args.samples_per_prompt <= 0:
        raise ValueError("--samples-per-prompt must be positive")

    device = resolve_device(args.device)
    generator, signature, global_step = load_generator_checkpoint(args.checkpoint, device)
    text_features = encode_prompts(
        prompts,
        model_name=signature["text_model_name"],
        max_length=int(signature["max_caption_length"]),
        expected_projection_dim=int(signature["text_embedding_dim"]),
        device=device,
    )
    records = generate_images(
        generator,
        text_features,
        prompts,
        samples_per_prompt=args.samples_per_prompt,
        seed=args.seed,
        output_dir=args.output_dir,
        device=device,
    )

    metadata = {
        "checkpoint": str(args.checkpoint.expanduser().resolve()),
        "architecture": signature["architecture"],
        "checkpoint_step": global_step,
        "text_model_name": signature["text_model_name"],
        "max_caption_length": int(signature["max_caption_length"]),
        "image_size": generator.image_size,
        "latent_dim": generator.latent_dim,
        "samples_per_prompt": args.samples_per_prompt,
        "seed": args.seed,
        "device": str(device),
        "outputs": records,
        "quality_claim": (
            "Inference execution only. Successful generation does not imply high semantic "
            "quality; consult the paired evaluation in the project report."
        ),
    }
    metadata_path = args.output_dir.expanduser() / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
