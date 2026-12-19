from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.sd_lora_pipeline import StableDiffusionLoRAGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an image with the trained COCO SD 1.5 LoRA.")
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--model-id", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="blurry, low quality, distorted")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path.home() / "sd_lora_runs" / "generated" / "sd15_coco_lora.png")
    args = parser.parse_args()

    generator = StableDiffusionLoRAGenerator(
        pretrained_model_id=args.model_id,
        adapter_dir=args.adapter_dir,
        device=args.device,
        model_revision=args.model_revision,
    )
    image, metadata = generator.generate(
        args.prompt,
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        lora_scale=args.lora_scale,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Image: {args.output.resolve()}")
    print(f"Metadata: {metadata_path.resolve()}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
