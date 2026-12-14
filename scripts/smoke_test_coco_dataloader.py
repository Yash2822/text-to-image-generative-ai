from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

# Support direct execution from the repository root on Windows and Linux.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load one real COCO image-caption batch from each selected split."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/coco_caption.yaml"),
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "both"),
        default="both",
    )
    args = parser.parse_args()

    # Import the ML stack only after argparse has handled --help. This keeps
    # command discovery usable even in environments without Transformers.
    from src.data.coco_dataloader import build_coco_dataloader
    from src.text.tokenizer import CLIPTextTokenizer
    from src.utils.config import load_config

    experiment = load_config(args.config)
    config = experiment.coco
    tokenizer = CLIPTextTokenizer(
        model_name=config.text_model_name,
        max_length=config.max_caption_length,
    )
    splits = ("train", "validation") if args.split == "both" else (args.split,)

    for split in splits:
        print(f"\n=== COCO {split.upper()} DATALOADER SMOKE TEST ===")
        dataloader = build_coco_dataloader(
            config=experiment,
            split=split,
            tokenizer=tokenizer,
            seed=42,
        )
        batch = next(iter(dataloader))
        tokenized = batch["tokenized_text"]

        print("Dataset image-caption pairs:", len(dataloader.dataset))
        print("Batch images:", tuple(batch["images"].shape))
        print("Image dtype/range:", batch["images"].dtype,
              float(batch["images"].min()), float(batch["images"].max()))
        print("Token IDs:", tuple(tokenized.input_ids.shape))
        print("Attention masks:", tuple(tokenized.attention_mask.shape))
        print("Image IDs:", batch["image_ids"].tolist())
        print("Caption IDs:", batch["caption_ids"].tolist())
        for index, caption in enumerate(batch["captions"], start=1):
            print(f"{index}. {caption}")

        del batch, dataloader
        gc.collect()

    print("\nCOCO dataloader smoke test: PASS")


if __name__ == "__main__":
    main()
