# Stable Diffusion 1.5 + COCO LoRA

This document describes the Task 5 Stable Diffusion 1.5 LoRA implementation and its measured result in the completed project.

The implementation fine-tunes **UNet attention LoRA weights** on a deterministic subset of COCO 2017 image-caption pairs. The SD 1.5 VAE and text encoder remain frozen, as do the base UNet weights. The base model repository is `stable-diffusion-v1-5/stable-diffusion-v1-5`.

The work is designed for the project's Windows/Python 3.10 environment and NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM. It does not replace the legacy shape CGAN, COCO text-GAN variants, CLIP text encoder, or base Stable Diffusion inference implementation.

## What is included

- `src/data/coco_lora_dataset.py`: deterministic selection of COCO caption-image rows, RGB conversion, center crop and normalization.
- `src/training/sd_lora_cache.py`: separate VAE-latent and text-embedding cache passes. The VAE and text encoder are not resident on the GPU simultaneously. Cache data is stored on CPU/disk.
- `src/training/sd_lora_config.py`: typed experiment configuration and validation.
- `src/training/sd_lora_trainer.py`: UNet attention LoRA training, mixed precision, gradient checkpointing, gradient accumulation, learning-rate scheduling, periodic checkpoints, resume validation and interruption/OOM handling.
- `src/inference/sd_lora_pipeline.py`: SD 1.5 base/adapter inference wrapper, including sequential CPU offload and VAE slicing for CUDA.
- `scripts/train_sd15_coco_lora.py`: training entrypoint.
- `scripts/generate_sd15_coco_lora.py`: prompt-to-image entrypoint.
- `scripts/evaluate_sd15_coco_lora.py`: paired base-versus-LoRA evaluation over fixed prompts and seeds, contact sheet, image paths and CPU CLIP scores.
- `docs/sd15_coco_lora_implementation_notes.md`: implementation details, memory boundaries and reproducibility notes.
- `tests/`: unit and mocked integration coverage for configuration, dataset, cache, trainer utilities, inference and resume/export control flow.

## Hardware profile and design choices

| Setting | Recorded value | Rationale |
|---|---:|---|
| Training resolution | 256 × 256 | Reduces activation memory for a 4 GB GPU |
| Training batch size | 1 | Limits UNet activation memory |
| Gradient accumulation | 1 | Baseline configuration |
| LoRA rank / alpha | 4 / 4 | Small adapter footprint |
| Precision | FP16 on CUDA | Reduces memory use |
| Gradient checkpointing | Enabled | Trades additional compute for lower activation memory |
| Training caption-image rows | 5,000 | Bounded deterministic COCO subset |
| Optimizer steps | 2,000 | Initial fine-tuning experiment |
| Trainable adapter parameters | 797,184 | Measured in the completed run |

The cache is CPU/disk resident. The selected profile uses bounded memory stages so that VAE encoding, text encoding and UNet training do not all compete for GPU memory at the same time. Sequential CPU offload is used for CUDA inference. This lowers GPU memory pressure at the cost of generation speed. Other processes using VRAM can still cause an out-of-memory error.

Training checkpoints, caches, generated images and evaluation artifacts are written under paths outside the Git repository, normally beneath `$HOME\sd_lora_runs`.

## Dependencies and environment

Use the same Python 3.10 virtual environment as the rest of the project. Install the additional LoRA dependencies without replacing the existing PyTorch/CUDA, Diffusers or Transformers installation:

```powershell
python -m pip install -r requirements-sd-lora.txt
```

Verify the installed environment:

```powershell
python -c "import torch, diffusers, transformers, peft, accelerate; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('diffusers', diffusers.__version__); print('transformers', transformers.__version__); print('peft', peft.__version__); print('accelerate', accelerate.__version__)"
```

The additional dependency file constrains PEFT to the compatible 0.20.x range for the project's Transformers 5.14.1 environment. Do not independently upgrade the core ML stack without rerunning the project tests and GPU smoke checks.

## Dataset configuration

The training script reads `configs/sd15_coco_lora.yaml`, which uses the project's COCO caption configuration and data loader. The relevant COCO paths are defined in `configs/coco_caption.yaml`:

- Annotation JSON directory: `%USERPROFILE%/fiftyone/coco-2017/raw`
- Training images: `D:/datasets/coco-2017/train2017`
- Validation images: `%USERPROFILE%/fiftyone/coco-2017/validation/data`

The LoRA run uses training caption rows only. Validation images/captions are not used for gradient updates. Multiple captions for one image remain separate image-caption rows. Up to 5,000 rows are selected deterministically with the configured seed.

## Reproducing the training run

### Small smoke run

The following command runs a small end-to-end smoke experiment. It creates a separate output directory and does not overwrite the full training run:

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

### Full recorded training configuration

```powershell
python scripts/train_sd15_coco_lora.py `
  --config configs/sd15_coco_lora.yaml `
  --device cuda `
  --run-name sd15_coco_lora `
  --output-dir "$HOME\sd_lora_runs\sd15_coco_lora"
```

The completed run used 5,000 caption-image rows, 256-pixel training crops, batch size 1, rank 4, alpha 4, FP16 and 2,000 optimizer steps. The run completed on the RTX 3050 Laptop GPU in approximately 1,376.15 seconds (22 minutes, 56 seconds), with peak allocated CUDA memory of approximately 1,759.2 MiB.

Expected output structure:

```text
sd15_coco_lora/
├── adapter/
│   └── pytorch_lora_weights.safetensors
├── cache/
├── checkpoint_latest.pt
├── config.json
├── metrics.csv
└── run_summary.json
```

Do not commit these outputs or caches to Git.

## Resume after interruption

Resume using the same run name, output directory and configuration:

```powershell
python scripts/train_sd15_coco_lora.py `
  --config configs/sd15_coco_lora.yaml `
  --device cuda `
  --run-name sd15_coco_lora `
  --output-dir "$HOME\sd_lora_runs\sd15_coco_lora" `
  --resume
```

Resume validation checks the experiment configuration, including model/revision, data fingerprint, resolution, rank/alpha, batch and accumulation settings, learning rate, warmup, optimizer-step target, precision and seed. If settings must change, start a new run name and output directory rather than resuming a checkpoint with incompatible parameter shapes or experiment semantics.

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

The recorded inference/evaluation setup uses 512 × 512 output, 25 inference steps and guidance scale 7.5. The training resolution and inference resolution are intentionally different: training was kept at 256 × 256 for memory reasons, while inference uses the SD 1.5 512 × 512 setting.

## Paired base-versus-LoRA evaluation

```powershell
python scripts/evaluate_sd15_coco_lora.py `
  --adapter-dir "$HOME\sd_lora_runs\sd15_coco_lora\adapter" `
  --device cuda `
  --seeds 42,43,44,45 `
  --steps 25 `
  --output-dir "$HOME\sd_lora_runs\sd15_coco_lora_evaluation"
```

The completed evaluation used eight fixed prompts and four matching seeds per prompt, producing 32 images per backend (64 total). Both backends used the same prompt, seed and generation settings. CLIP scoring ran on CPU to avoid competing with the 4 GB GPU during generation.

Recorded mean CLIP cosine results:

| Backend | Mean CLIP cosine |
|---|---:|
| Base Stable Diffusion 1.5 | 0.3142789351 |
| Stable Diffusion 1.5 + COCO LoRA | 0.3100747857 |
| LoRA minus base | −0.0042041494 |

Four prompts favoured the LoRA and four favoured the base model. The aggregate score favoured the base model by approximately 1.34% relative to its score.

CLIP cosine is an alignment proxy, not a comprehensive image-quality metric. It does not fully measure realism, object count, spatial relations, visual appeal or diversity. The evaluation contains only eight prompts and four seeds, so the score difference should not be presented as a universal or statistically conclusive regression.

## Gradio integration

Task 6 exposes two supported generation backends:

1. `Stable Diffusion 1.5 (Recommended)`
2. `Stable Diffusion 1.5 + COCO LoRA (Experimental)`

The LoRA adapter directory can be supplied through the Gradio control or the `SD15_COCO_LORA_ADAPTER_DIR` environment variable. Example:

```powershell
$env:SD15_COCO_LORA_ADAPTER_DIR = "$HOME\sd_lora_runs\sd15_coco_lora\adapter"
python -m app.gradio_app
```

A missing/invalid adapter is an explicit initialization failure. The app does not silently fall back to the base model while reporting LoRA as active. It loads only one full pipeline at a time and serializes GPU operations.

The user performed real local Gradio generations with Base SD 1.5 and the COCO LoRA on the RTX 3050. In the supplied visual comparison, Base SD 1.5 produced the better-looking output. The adapter therefore remains experimental; Base SD 1.5 remains the default. Do not describe the LoRA as an image-quality improvement.

## Tests and validation status

The complete repository test suite was run in the user's Windows Python 3.10 virtual environment on 17 December 2026:

```text
pytest -q
332 passed in 39.55s
```

This full-suite result includes the repository's Task 5 LoRA dataset, configuration, cache, trainer, inference and mocked integration coverage, plus the Gradio integration tests. It supersedes the earlier standalone package note that referred to 21 unit tests and a CPU-only validation environment; that earlier note described the initial package-validation environment, not the completed user's project environment.

The user's environment completed the actual COCO LoRA training run and performed real Base SD 1.5 and LoRA generation through the Gradio application. The 332-test result is automated regression evidence and does not by itself certify every manual lifecycle scenario. Record backend switching, adapter strength-zero behavior, saved metadata and memory status in the Task 6 manual acceptance record when those exact checks have been confirmed.

## Limitations and next experiments

- The adapter did not demonstrate an aggregate CLIP-score improvement over Base SD 1.5.
- The evaluation set is small and CLIP cosine is an imperfect proxy.
- Training used a bounded subset and low-resolution crops to fit a 4 GB GPU.
- Increasing rank, resolution, training duration or data volume is not automatically beneficial and may exceed the available VRAM.
- Any LoRA V2 experiment should use a new output directory and a separate Git branch, preserve the current adapter/evaluation as the baseline, and change one principal factor at a time.

## Technical references

- [Diffusers PEFT adapter API](https://huggingface.co/docs/diffusers/v0.39.0/en/api/loaders/peft)
- [Diffusers LoRA training guide](https://huggingface.co/docs/diffusers/main/training/lora)
- [PEFT releases](https://github.com/huggingface/peft/releases)
