# Stable Diffusion 1.5 + COCO LoRA

This is the Task 5 implementation for the existing text-to-image project. It fine-tunes **UNet attention LoRA weights** on COCO image-caption pairs while keeping the Stable Diffusion VAE, text encoder, and base UNet weights frozen. The base model is `stable-diffusion-v1-5/stable-diffusion-v1-5`, the current Diffusers-compatible SD 1.5 mirror. The former `runwayml/stable-diffusion-v1-5` repository is marked deprecated. The model is distributed under the CreativeML OpenRAIL-M license; review its terms before redistributing adapters or generated model files.

The implementation is designed around the project's existing COCO configuration and the RTX 3050 Laptop GPU with 4 GB VRAM. It does not replace the legacy CGAN, V2 GAN, CLIP encoder, or existing base Stable Diffusion inference wrapper.

## What is included

- `src/data/coco_lora_dataset.py`: deterministic COCO caption-pair selection, RGB conversion, center crop, and `[-1, 1]` normalization.
- `src/training/sd_lora_cache.py`: separate VAE-latent and text-embedding cache passes. VAE and text encoder are not resident on the GPU simultaneously. Cache is stored on CPU/disk.
- `src/training/sd_lora_config.py`: typed experiment config and validation.
- `src/training/sd_lora_trainer.py`: UNet attention LoRA training, FP16, gradient checkpointing, optional xFormers, gradient accumulation, cosine LR schedule, periodic checkpoints, safe resume, and interruption/OOM checkpoint handling.
- `src/inference/sd_lora_pipeline.py`: base or LoRA SD 1.5 inference using sequential CPU offload and VAE slicing on CUDA.
- `scripts/train_sd15_coco_lora.py`: training entrypoint.
- `scripts/generate_sd15_coco_lora.py`: prompt-to-image entrypoint.
- `scripts/evaluate_sd15_coco_lora.py`: paired base-versus-LoRA evaluation over eight fixed prompts and matching seeds, contact sheet, image paths, and CPU CLIP scores.
- `docs/sd15_coco_lora_implementation_notes.md`: training objective, memory boundaries, and reproducibility notes.
- `tests/`: focused unit tests for config, dataset, cache validation, trainer utilities, and mocked trainer/resume control flow.

The existing project module `src/data/coco_annotations.py` and existing `src/utils/config.py` are dependencies and are not duplicated here.

## Hardware profile and design choices

| Setting | Default | Reason |
|---|---:|---|
| Training resolution | 256 | Reduces activation memory on a 4 GB GPU. |
| Training batch size | 1 | Keeps UNet activation memory low. |
| Gradient accumulation | 1 | Explicit baseline; increase only if needed. |
| LoRA rank / alpha | 4 / 4 | Small adapter footprint. |
| Precision | FP16 on CUDA | Reduces parameter and activation memory. |
| Gradient checkpointing | Enabled | Trades compute for lower activation memory. |
| xFormers | Enabled if importable | Otherwise Diffusers/PyTorch uses its normal attention backend. |
| Cached caption pairs | 5,000 | Bounded initial subset of COCO's training captions. |
| Optimizer steps | 2,000 | Initial fine-tuning run, not full-dataset training. |

The cache is CPU-resident. For 5,000 rows, the expected text-embedding tensor is roughly 590 MB in FP16, plus a comparatively small latent tensor. Keep sufficient system RAM and disk space available. On CUDA/FP16, the implementation explicitly requests the model repository's `fp16` Safetensors variant for the UNet, VAE, text encoder, and inference pipeline. The repository publishes these smaller variants alongside full-precision weights. CPU/full-precision mode uses the regular weights.

This is a practical low-VRAM profile, not a guarantee that every Windows GPU state can fit the UNet. Other applications using VRAM can still cause an OOM. The run records actual peak allocated CUDA memory when training completes. Training checkpoints, caches, generated images, and evaluation artifacts default to folders under `$HOME\sd_lora_runs`, outside the Git repository.

## Install into the existing project

Extract the archive into the root of the existing repository, preserving the directory structure. The release contains new, task-specific filenames. It must not replace the existing `src/utils/config.py`, `src/data/coco_annotations.py`, or the existing Stable Diffusion baseline wrapper. If the extractor reports an overwrite of an existing project file, cancel and inspect it before proceeding.

Activate the same Python 3.10 project virtual environment that contains the existing Torch, Diffusers, and Transformers installation, then install only the additional dependencies:

```powershell
python -m pip install -r requirements-sd-lora.txt
```

This requirements file deliberately does not reinstall or upgrade Torch, CUDA, Diffusers, or Transformers. It adds PEFT and Accelerate. The PEFT range is `>=0.20.0,<0.21`. The current Transformers 5 PEFT guidance requires PEFT 0.20.0 or newer. The PEFT 0.21.1 release requires Transformers 5.17 or newer, above the project environment version 5.14.1, so the range keeps PEFT on 0.20.x while retaining Python 3.10 support.

Check the environment:

```powershell
python -c "import torch, diffusers, transformers, peft, accelerate; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('diffusers', diffusers.__version__); print('transformers', transformers.__version__); print('peft', peft.__version__); print('accelerate', accelerate.__version__)"
```

## Dataset configuration

The script reads the existing `configs/coco_caption.yaml` through `src/utils/config.py`. It expects the COCO config object to expose:

- `coco.annotation_dir`, containing `instances_train2017.json` and `captions_train2017.json`.
- `coco.train_image_dir`, containing the COCO 2017 training images.

The dataset uses training captions only. It does not use COCO validation images or validation captions for gradient updates. Multiple captions belonging to one image remain separate rows. Up to 5,000 caption rows are selected deterministically using seed 42.

## Run the end-to-end smoke test

Run this once before the full experiment. It verifies model loading, both cache passes, LoRA injection, forward/backward, checkpoint export, and adapter writing on the target GPU:

```powershell
python scripts/train_sd15_coco_lora.py `
  --config configs/sd15_coco_lora.yaml `
  --device cuda `
  --run-name sd15_coco_lora_smoke `
  --output-dir "$HOME\sd_lora_runs\sd15_coco_lora_smoke" `
  --max-train-samples 64 `
  --max-steps 10 `
  --lr-warmup-steps 2
```

The smoke test downloads/caches the same SD 1.5 components as the full run and creates a separate 64-row cache. It does not modify the full-run output directory.

## Full training run

```powershell
python scripts/train_sd15_coco_lora.py `
  --config configs/sd15_coco_lora.yaml `
  --device cuda `
  --run-name sd15_coco_lora `
  --output-dir "$HOME\sd_lora_runs\sd15_coco_lora"
```

With defaults, this uses 5,000 COCO caption pairs, 256-pixel training crops, batch size 1, rank 4, and 2,000 optimizer steps. Do not commit the output directory or cache into Git.

Expected run outputs:

```text
sd15_coco_lora/
├── adapter/
│   └── pytorch_lora_weights.safetensors
├── cache/
│   └── stable-diffusion-v1-5_*.pt
├── checkpoint_latest.pt
├── config.json
├── metrics.csv
└── run_summary.json
```

### Resume after interruption

A Ctrl+C during training saves the latest completed optimizer step and adapter. Resume with the **same** run configuration:

```powershell
python scripts/train_sd15_coco_lora.py `
  --config configs/sd15_coco_lora.yaml `
  --device cuda `
  --run-name sd15_coco_lora `
  --output-dir "$HOME\sd_lora_runs\sd15_coco_lora" `
  --resume
```

Resume validates the complete experiment configuration, including the model, model revision, dataset fingerprint, resolution, rank/alpha, batch and accumulation settings, learning rate, warmup, total optimizer steps, precision, and seed. Keep the same settings. If the GPU OOMs and you need to lower resolution or rank, start a **new run name/output directory**. Do not attempt to resume a checkpoint with different LoRA parameter shapes.

## Generate an image

```powershell
python scripts/generate_sd15_coco_lora.py `
  --adapter-dir "$HOME\sd_lora_runs\sd15_coco_lora\adapter" `
  --device cuda `
  --prompt "A black motorcycle parked in front of a garage." `
  --seed 42 `
  --steps 25 `
  --width 512 `
  --height 512 `
  --output "$HOME\sd_lora_runs\generated\sd15_coco_lora_motorcycle.png"
```

The inference wrapper uses sequential CPU offload and VAE slicing for CUDA. The default generation resolution is 512, matching SD 1.5's native training resolution; training itself is kept at 256 for the GPU memory budget.

## Compare base SD 1.5 against the LoRA

```powershell
python scripts/evaluate_sd15_coco_lora.py `
  --adapter-dir "$HOME\sd_lora_runs\sd15_coco_lora\adapter" `
  --device cuda `
  --seeds 42,43,44,45 `
  --steps 25 `
  --output-dir "$HOME\sd_lora_runs\sd15_coco_lora_evaluation"
```

This produces paired base/LoRA outputs for the same eight prompts and same seeds, a contact sheet, paired image paths, per-image CLIP scores, and `evaluation.json` with mean CLIP cosine scores. CLIP scoring runs on CPU so it does not compete with the 4 GB GPU used for image generation. CLIP cosine is only a comparative proxy; inspect the images and do not treat the score as a definitive image-quality measure.

## Unit tests

Run the focused release tests from the repository root:

```powershell
python -m pytest -q tests
```

## Validation status

The release passes its 21 unit tests and Python bytecode compilation in the package validation environment. One mocked trainer integration test exercises the optimizer, checkpoint, resume, and adapter-export control flow without claiming compatibility with a real Diffusers installation. That environment has CPU-only Torch and does not have Diffusers, Transformers, PEFT, Accelerate, or access to the user's COCO files. Therefore, the actual SD 1.5 model download, CUDA cache passes, LoRA gradient step, safetensors export/load, and RTX 3050 VRAM fit remain to be verified in the user's project environment by the smoke command above.

## Technical references

- Diffusers v0.39.0 PEFT adapter API: https://huggingface.co/docs/diffusers/v0.39.0/en/api/loaders/peft
- Diffusers LoRA training guide: https://huggingface.co/docs/diffusers/main/training/lora
- PEFT releases and Transformers v5 compatibility notes: https://github.com/huggingface/peft/releases
