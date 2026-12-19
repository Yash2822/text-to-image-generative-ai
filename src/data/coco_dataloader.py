from __future__ import annotations

from typing import Callable, Literal

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from src.data.coco_annotations import COCOAnnotationLoader
from src.data.coco_caption_collate import COCOCaptionCollator, TextTokenizer
from src.data.coco_caption_dataset import COCOCaptionDataset
from src.data.coco_image_transforms import COCOResizePad
from src.utils.config import COCODataConfig, ExperimentConfig

COCOSplit = Literal["train", "validation"]


def build_coco_dataloader(
    config: COCODataConfig | ExperimentConfig,
    split: COCOSplit,
    tokenizer: TextTokenizer,
    *,
    shuffle: bool | None = None,
    seed: int = 42,
    drop_last: bool = False,
    sampler_factory: Callable[[Dataset], Sampler[int]] | None = None,
) -> DataLoader:
    """Build a COCO image-caption DataLoader for one official split."""
    if split not in ("train", "validation"):
        raise ValueError("split must be 'train' or 'validation'")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not isinstance(drop_last, bool):
        raise TypeError("drop_last must be a boolean")
    if shuffle is not None and not isinstance(shuffle, bool):
        raise TypeError("shuffle must be a boolean or None")
    if sampler_factory is not None and not callable(sampler_factory):
        raise TypeError("sampler_factory must be callable or None")
    if sampler_factory is not None and shuffle is True:
        raise ValueError("shuffle=True cannot be combined with sampler_factory")

    split_suffix = "train2017" if split == "train" else "val2017"
    coco_config = config.coco if isinstance(config, ExperimentConfig) else config
    annotation_dir = coco_config.resolved_annotation_dir
    instances_path = annotation_dir / f"instances_{split_suffix}.json"
    captions_path = annotation_dir / f"captions_{split_suffix}.json"
    image_dir = coco_config.image_dir_for(split)

    loader = COCOAnnotationLoader(
        instances_path=instances_path,
        captions_path=captions_path,
    )
    transform = COCOResizePad(
        image_size=coco_config.image_size,
        image_range=coco_config.image_range,
    )
    dataset = COCOCaptionDataset(
        loader=loader,
        image_dir=image_dir,
        transform=transform,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    effective_shuffle = split == "train" if shuffle is None else shuffle
    sampler = sampler_factory(dataset) if sampler_factory is not None else None
    if sampler_factory is not None and sampler is None:
        raise TypeError("sampler_factory must return a PyTorch Sampler, not None")
    if sampler is not None and not isinstance(sampler, Sampler):
        raise TypeError("sampler_factory must return a PyTorch Sampler")

    collator = COCOCaptionCollator(tokenizer)
    kwargs = {
        "dataset": dataset,
        "batch_size": coco_config.batch_size,
        "shuffle": effective_shuffle if sampler is None else False,
        "sampler": sampler,
        "num_workers": coco_config.num_workers,
        "pin_memory": coco_config.pin_memory,
        "drop_last": drop_last,
        "collate_fn": collator,
        "generator": generator,
    }
    # persistent_workers and prefetch_factor are invalid/unhelpful with zero
    # workers. Keep Windows' conservative default (num_workers=0) supported.
    if coco_config.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2

    return DataLoader(**kwargs)
