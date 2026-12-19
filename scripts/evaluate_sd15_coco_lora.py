from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image, ImageDraw

from src.inference.sd_lora_pipeline import StableDiffusionLoRAGenerator


PROMPTS = [
    "A black motorcycle parked in front of a garage.",
    "An office cubicle with four different types of computers.",
    "A small white toilet in a cramped bathroom.",
    "A brown dog running through green grass.",
    "A red bus driving along a city street.",
    "A group of people flying kites on a beach.",
    "A passenger airplane taking off from an airport runway.",
    "A bowl of fresh fruit on a kitchen table.",
]


def parse_seeds(raw: str) -> list[int]:
    try:
        seeds = [int(item.strip()) for item in raw.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if not seeds or any(seed < 0 for seed in seeds):
        raise argparse.ArgumentTypeError("provide at least one non-negative seed")
    return seeds


def make_contact_sheet(records: list[dict], output_path: Path, width: int = 320) -> None:
    columns = 4
    label_height = 44
    margin = 12
    cells = []
    for record in records:
        image = record["image"].convert("RGB")
        height = round(width * image.height / image.width)
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        cell = Image.new("RGB", (width, height + label_height), "white")
        cell.paste(image, (0, label_height))
        draw = ImageDraw.Draw(cell)
        draw.text((5, 4), record["label"], fill="black")
        cells.append(cell)

    rows = (len(cells) + columns - 1) // columns
    cell_h = max(cell.height for cell in cells)
    sheet = Image.new(
        "RGB",
        (columns * width + (columns + 1) * margin, rows * cell_h + (rows + 1) * margin),
        "#d9d9d9",
    )
    for index, cell in enumerate(cells):
        x = margin + (index % columns) * (width + margin)
        y = margin + (index // columns) * (cell_h + margin)
        sheet.paste(cell, (x, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def _extract_clip_features(output, field_name: str) -> torch.Tensor:
    """Handle both Transformers 4.x tensor and Transformers 5.x model-output APIs."""
    if isinstance(output, torch.Tensor):
        features = output
    elif hasattr(output, "pooler_output") and isinstance(output.pooler_output, torch.Tensor):
        # Transformers 5.x returns BaseModelOutputWithPooling. CLIP's projected
        # image/text embeddings are in pooler_output, not last_hidden_state.
        features = output.pooler_output
    elif isinstance(output, (tuple, list)):
        # BaseModelOutputWithPooling.to_tuple(): (last_hidden_state, pooler_output, ...)
        if len(output) > 1 and isinstance(output[1], torch.Tensor):
            features = output[1]
        elif output and isinstance(output[0], torch.Tensor):
            features = output[0]
        else:
            raise TypeError(f"Could not extract {field_name} from CLIP output tuple")
    else:
        raise TypeError(
            f"Unsupported {field_name} output type: {type(output).__name__}. "
            "Expected a tensor or an output containing pooler_output."
        )

    if features.ndim != 2:
        raise ValueError(
            f"Expected projected {field_name} embeddings with shape [batch, features], "
            f"got {tuple(features.shape)}"
        )
    return features


def load_saved_records(output_dir: Path, seeds: list[int]) -> list[dict]:
    """Load previously generated base/LoRA images without rerunning diffusion."""
    records: list[dict] = []
    missing: list[Path] = []
    for model_name in ("base", "lora"):
        for prompt_index, prompt in enumerate(PROMPTS, start=1):
            for seed in seeds:
                image_path = output_dir / model_name / f"prompt_{prompt_index:02d}_seed_{seed}.png"
                if not image_path.is_file():
                    missing.append(image_path)
                    continue
                with Image.open(image_path) as image_file:
                    image = image_file.convert("RGB").copy()
                records.append(
                    {
                        "model": model_name,
                        "prompt_index": prompt_index,
                        "prompt": prompt,
                        "seed": seed,
                        "image": image,
                        "image_path": str(image_path.resolve()),
                        "metadata": {},
                    }
                )
    if missing:
        preview = "\n".join(str(path) for path in missing[:10])
        suffix = f"\n... and {len(missing) - 10} more" if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"--score-only could not find {len(missing)} expected generated image(s):\n"
            f"{preview}{suffix}\nRun evaluation without --score-only to generate the missing images."
        )
    return records


def score_with_clip(records: list[dict], clip_model_id: str) -> tuple[dict[str, float], list[dict]]:
    """CPU-only CLIP scoring avoids competing with 4 GB GPU inference memory."""
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise RuntimeError("Install the project's Transformers dependency to calculate CLIP scores") from exc

    model = CLIPModel.from_pretrained(clip_model_id).to("cpu").eval()
    processor = CLIPProcessor.from_pretrained(clip_model_id)
    scores: dict[str, float] = {}
    detailed_scores: list[dict] = []
    with torch.inference_mode():
        for model_name in ("base", "lora"):
            subset = [record for record in records if record["model"] == model_name]
            images = [record["image"] for record in subset]
            texts = [record["prompt"] for record in subset]
            model_scores: list[float] = []
            batch_size = 8
            for start in range(0, len(subset), batch_size):
                end = min(start + batch_size, len(subset))
                inputs = processor(
                    text=texts[start:end],
                    images=images[start:end],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                image_output = model.get_image_features(pixel_values=inputs["pixel_values"])
                text_output = model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
                image_features = _extract_clip_features(image_output, "image")
                text_features = _extract_clip_features(text_output, "text")
                image_features = image_features / image_features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                cosine_scores = (image_features * text_features).sum(dim=-1).tolist()
                for record, cosine in zip(subset[start:end], cosine_scores):
                    model_scores.append(float(cosine))
                    detailed_scores.append(
                        {
                            "model": model_name,
                            "prompt_index": record["prompt_index"],
                            "seed": record["seed"],
                            "prompt": record["prompt"],
                            "clip_cosine": float(cosine),
                        }
                    )
            scores[model_name] = sum(model_scores) / max(len(model_scores), 1)
    del model, processor
    gc.collect()
    return scores, detailed_scores


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired base-SD1.5 vs COCO-LoRA evaluation using fixed prompts and seeds."
    )
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--model-id", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("42,43,44,45"))
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--clip-model-id", default="openai/clip-vit-base-patch32")
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "sd_lora_runs" / "sd15_coco_lora_evaluation")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Reuse generated images already saved in --output-dir; do not rerun diffusion.",
    )
    args = parser.parse_args()

    if args.steps <= 0:
        parser.error("--steps must be positive")
    if not 0.0 <= args.guidance_scale <= 30.0:
        parser.error("--guidance-scale must be in [0, 30]")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.score_only:
        print("=== SCORE-ONLY MODE: REUSING SAVED IMAGES ===")
        records = load_saved_records(args.output_dir, args.seeds)
        print(f"Loaded {len(records)} images from {args.output_dir}")
    else:
        records: list[dict] = []
        model_specs = [
            ("base", None),
            ("lora", args.adapter_dir),
        ]

        for model_name, adapter_dir in model_specs:
            print(f"Loading {model_name.upper()} Stable Diffusion 1.5...")
            generator = StableDiffusionLoRAGenerator(
                pretrained_model_id=args.model_id,
                model_revision=args.model_revision,
                adapter_dir=adapter_dir,
                device=args.device,
            )
            for prompt_index, prompt in enumerate(PROMPTS, start=1):
                for seed in args.seeds:
                    image, metadata = generator.generate(
                        prompt,
                        width=args.width,
                        height=args.height,
                        steps=args.steps,
                        guidance_scale=args.guidance_scale,
                        seed=seed,
                        lora_scale=args.lora_scale,
                    )
                    image_path = args.output_dir / model_name / f"prompt_{prompt_index:02d}_seed_{seed}.png"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    image.save(image_path)
                    records.append(
                        {
                            "model": model_name,
                            "prompt_index": prompt_index,
                            "prompt": prompt,
                            "seed": seed,
                            "image": image.copy(),
                            "image_path": str(image_path.resolve()),
                            "metadata": metadata,
                        }
                    )
                    print(f"  {model_name}: prompt {prompt_index}/8, seed={seed}")
            del generator
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    scores, detailed_scores = score_with_clip(records, args.clip_model_id)
    score_delta = scores["lora"] - scores["base"]
    clip_lookup = {
        (row["model"], row["prompt_index"], row["seed"]): row["clip_cosine"]
        for row in detailed_scores
    }

    sheet_records = []
    record_lookup = {
        (record["model"], record["prompt_index"], record["seed"]): record
        for record in records
    }
    for prompt_index, prompt in enumerate(PROMPTS, start=1):
        for model_name in ("base", "lora"):
            for seed in args.seeds:
                record = record_lookup[(model_name, prompt_index, seed)]
                sheet_records.append(
                    {
                        "image": record["image"],
                        "label": f"P{prompt_index} {model_name.upper()} S{seed}",
                    }
                )
    make_contact_sheet(sheet_records, args.output_dir / "comparison_grid.png")

    rows = []
    for prompt_index, prompt in enumerate(PROMPTS, start=1):
        for seed in args.seeds:
            rows.append(
                {
                    "prompt_index": prompt_index,
                    "prompt": prompt,
                    "seed": seed,
                    "base_image": record_lookup[("base", prompt_index, seed)]["image_path"],
                    "lora_image": record_lookup[("lora", prompt_index, seed)]["image_path"],
                    "base_clip_cosine": clip_lookup[("base", prompt_index, seed)],
                    "lora_clip_cosine": clip_lookup[("lora", prompt_index, seed)],
                    "clip_delta": (
                        clip_lookup[("lora", prompt_index, seed)]
                        - clip_lookup[("base", prompt_index, seed)]
                    ),
                }
            )
    with (args.output_dir / "paired_images.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (args.output_dir / "clip_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(detailed_scores[0]))
        writer.writeheader()
        writer.writerows(detailed_scores)

    summary = {
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "clip_model_id": args.clip_model_id,
        "prompts": PROMPTS,
        "seeds": args.seeds,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "resolution": [args.width, args.height],
        "lora_scale": args.lora_scale,
        "clip_mean_cosine": scores,
        "lora_minus_base_clip_cosine": score_delta,
        "clip_scores": detailed_scores,
        "interpretation": "CLIP cosine is a comparative proxy, not a definitive image-quality metric.",
        "comparison_grid": str((args.output_dir / "comparison_grid.png").resolve()),
    }
    (args.output_dir / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
