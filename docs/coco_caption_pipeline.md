# COCO image-caption input pipeline

This is the first reusable image-caption data path for COCO 2017. It reuses
`COCOAnnotationLoader`, the existing `CLIPTextTokenizer`, and
`TokenizedText`. It does not modify the source COCO JSON files or image files.

## Data semantics

- One dataset row represents one COCO caption annotation, not one unique image.
- An image with five captions therefore appears in five image-caption pairs.
- Images are decoded lazily in `__getitem__`; decoded pixels are not cached.
- Captions are preserved as supplied. The existing text preprocessor strips
  outer whitespace before tokenization; it does not rewrite caption wording.
- With the initial `num_workers: 0` setting, the collator tokenizes in the
  main process and returns `TokenizedText`, which can be passed directly to
  `CLIPTextEncoder.encode`. With workers enabled, PyTorch runs collation in
  worker processes; benchmark this before increasing `num_workers`.

## Image transform

`COCOResizePad` scales the longer edge to `image_size`, preserves aspect ratio,
and centers the resized image on a square canvas. It avoids both geometric
stretching and center-cropping. It returns float32 CHW tensors in `[0, 1]` or
`[-1, 1]`.

The provided config uses 256 pixels only as an initial data-loader smoke-test
resolution. This is not a final training resolution. Set a model-appropriate
size in the experiment config after the model/data contract is settled. The
text model name and maximum sequence length are also configurable. The
transform is deterministic and contains no train-time random augmentation.

## Configuration and paths

Edit `configs/coco_caption.yaml` if the local dataset paths differ. On this
Windows setup the expected locations are:

- annotations: `%USERPROFILE%/fiftyone/coco-2017/raw`
- training images: `D:/datasets/coco-2017/train2017`
- validation images: `%USERPROFILE%/fiftyone/coco-2017/validation/data`

`num_workers: 0` is intentional for the first Windows run. The existing
annotation loader retains the parsed COCO structures in memory; spawned
workers can duplicate substantial memory. Increase workers only after
benchmarking memory and throughput. The COCO section is loaded through the
project's existing `load_config` / `ExperimentConfig` system.

## Smoke test

Run from the repository root after the tokenizer files are installed and the
CLIP tokenizer is cached or downloadable:

```powershell
python scripts/smoke_test_coco_dataloader.py --split both
```

The smoke test loads one batch from each split and reports tensor shapes,
value range, token shapes, and IDs. It does not iterate the entire dataset or
start model training.

## Training integration

```python
from src.data.coco_dataloader import build_coco_dataloader
from src.text.tokenizer import CLIPTextTokenizer
from src.utils.config import load_config

experiment = load_config("configs/coco_caption.yaml")
tokenizer = CLIPTextTokenizer(
    model_name=experiment.coco.text_model_name,
    max_length=experiment.coco.max_caption_length,
)
train_loader = build_coco_dataloader(experiment, "train", tokenizer, seed=42)

batch = next(iter(train_loader))
images = batch["images"]
tokenized_text = batch["tokenized_text"]
# text_embeddings = clip_encoder.encode(tokenized_text)
```

Do not feed the `[0, 1]` image tensors directly into a model that expects
`[-1, 1]`; select `image_range: minus_one_one` or convert at the model boundary.
The two known zero-height instance boxes do not affect this caption-pair
pipeline because it does not consume object bounding boxes.
