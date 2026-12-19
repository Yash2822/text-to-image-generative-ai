# COCO Data Directory

This directory contains documentation and may contain local dataset folders during development. Raw COCO files, processed tensors, tokenization caches, image caches and generated data are not committed to Git. They are large, reproducible inputs or experiment artifacts and are excluded by `.gitignore`.

## Expected local layout

The project uses COCO 2017 train and validation splits. The active paths are configured in `configs/coco_caption.yaml`:

| Setting | Default local path |
|---|---|
| Annotation JSON directory | `%USERPROFILE%/fiftyone/coco-2017/raw` |
| Training images | `D:/datasets/coco-2017/train2017` |
| Validation images | `%USERPROFILE%/fiftyone/coco-2017/validation/data` |

The annotation directory is expected to contain the relevant COCO instance and caption JSON files, including:

```text
raw/
├── instances_train2017.json
├── captions_train2017.json
├── instances_val2017.json
└── captions_val2017.json
```

The training and validation image directories contain their corresponding COCO image files. Change the values in `configs/coco_caption.yaml` to match the local machine. The configuration resolves Windows environment variables such as `%USERPROFILE%` when constructing paths.

## Directory conventions

```text
data/
├── README.md
├── raw/          # optional local copies/symlinks of untouched source data
└── processed/    # optional local derived artifacts; do not commit
```

The current COCO pipeline reads image files lazily from the configured source directories. It does not require copying the dataset into `data/raw`. Training caches for Stable Diffusion LoRA are stored under the configured run directory, normally outside the repository (for example, `$HOME\sd_lora_runs\sd15_coco_lora\cache`).

## Dataset acquisition note

`scripts/download_coco.py` is a FiftyOne-based helper that acquires the COCO 2017 **validation detection** split. It is not a complete downloader for both train/validation images and all four instance/caption annotation JSON files required by every project workflow. Confirm that the COCO caption and instance annotation archives and both image splits are present before running the full audits or training jobs.

## Audit the dataset

Run a complete validation split audit using the configured default annotation root:

```powershell
python scripts/audit_coco_dataset.py --split validation
```

Run a complete training split audit with an explicit separate image directory:

```powershell
python scripts/audit_coco_dataset.py `
  --split train `
  --data-root "$HOME\fiftyone\coco-2017\raw" `
  --instances "$HOME\fiftyone\coco-2017\raw\instances_train2017.json" `
  --captions "$HOME\fiftyone\coco-2017\raw\captions_train2017.json" `
  --images "D:\datasets\coco-2017\train2017"
```

A full audit decodes and dimension-checks all images. `--max-image-checks` and `--skip-image-decode` are diagnostic modes and must report `INCOMPLETE`, not a full pass. Audit reports and visualizations are written to `outputs/task1/` by default; those outputs are not source data and should not be committed wholesale.

## Smoke-test the image-caption loader

After the COCO data and CLIP tokenizer are available:

```powershell
python scripts/smoke_test_coco_dataloader.py --config configs/coco_caption.yaml --split both
```

This loads one batch from each split and reports image tensor shapes/ranges, token IDs, attention masks and sample IDs. It does not run model training.

The caption dataset is indexed by caption annotation. An image with multiple captions therefore appears in multiple image-caption rows. The project uses the `openai/clip-vit-base-patch32` tokenizer with a maximum sequence length of 77 for the COCO GAN path. Stable Diffusion 1.5 uses its own tokenizer and text encoder and does not consume these 512-dimensional CLIP text embeddings directly.

## Recorded audit statistics

The completed COCO 2017 audit recorded:

| Split | Images | Categories | Object annotations | Captions |
|---|---:|---:|---:|---:|
| Train 2017 | 118,287 | 80 | 860,001 | 591,753 |
| Validation 2017 | 5,000 | 80 | 36,781 | 25,014 |

Two training bounding-box annotations had non-positive height. They were documented as source-data anomalies; the original COCO annotation JSON was not edited to force a clean audit.

## Storage and version control

Keep source datasets, derived arrays/tensors, downloaded model files, caches, generated samples, training checkpoints and run logs outside Git. The repository should contain code, small configuration files and documentation that describe how to recreate those artifacts.
