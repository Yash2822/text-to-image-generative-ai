# Six-Task Showcase Runner: Implementation and Design Record

**Status:** Implemented and published in GitHub release [`v1.1.0`](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.1.0); the release tag retains its original commit (`55461c3`).  
**Entry point:** `app/project_showcase.py`  
**Configuration:** `configs/showcase.yaml`  
**Tests:** `tests/test_project_showcase.py`

## Purpose

The Showcase Runner provides a reproducible demonstration of the six existing project work packages using the project's configured COCO data, saved checkpoints, model caches and LoRA adapter. It is a supplementary validation/presentation utility, not a seventh model-development task. It does not train models, replace the original task implementations or claim that successful inference implies good image quality.

## Command interface

```powershell
# Fast preflight: configuration, dependencies, paths, imports and Gradio construction.
python -m app.project_showcase --profile quick

# Full sequential demonstration using the existing artifacts.
python -m app.project_showcase --profile full --device cuda

# Run selected stages while debugging.
python -m app.project_showcase --profile quick --only 1,2,6

# Run the showcase and launch the local Gradio UI afterward.
python -m app.project_showcase --profile full --device cuda --launch-ui
```

## Six stages

| Stage | Work package | Quick profile | Full profile |
|---|---|---|---|
| 1 | COCO audit/data | Validate config paths and annotation/image directory presence | Validate train/validation annotation structures and decode configured representative samples; the original full audit remains separate evidence |
| 2 | CLIP text processing | Validate tokenizer/encoder interfaces and expected tensor contract | Load tokenizer/encoder, encode fixed captions and verify expected shape and finite values |
| 3 | Conditional GAN | Validate architecture/config/checkpoint prerequisites | Load the saved V2 baseline EMA generator and generate a fixed-seed sample grid |
| 4 | Attention GAN | Validate attention architecture/config/checkpoint prerequisites | Load the saved V2 attention EMA generator and generate matched fixed-seed samples |
| 5 | Diffusion/LoRA | Validate Base SD 1.5 config and adapter files | Generate Base SD 1.5 and COCO LoRA images with matched settings |
| 6 | Gradio application | Construct Blocks and validate backend registry/queue settings | Construct Blocks and validate backend registry/queue settings; the stage does not itself open a browser session |

## Checkpoint and adapter configuration

The runner deliberately requires exact GAN checkpoint paths rather than guessing between older pilot checkpoints. Configure these values in `configs/showcase.yaml` or set the environment variables below:

```powershell
$env:COCO_TEXT_GAN_V2_BASELINE_CHECKPOINT = Join-Path $HOME "coco_text_gan_runs\coco_gan_v2_baseline_seed42\checkpoint_latest.pt"
$env:COCO_TEXT_GAN_V2_ATTENTION_CHECKPOINT = Join-Path $HOME "coco_text_gan_runs\coco_gan_v2_attention_seed42\checkpoint_latest.pt"
$env:SD15_COCO_LORA_ADAPTER_DIR = Join-Path $HOME "sd_lora_runs\sd15_coco_lora\adapter"
```

Do not commit these local model artifacts, generated images or dataset files. The runner writes its results beneath `outputs/project_showcase/<run-id>/`.

## Execution and GPU lifecycle

The full profile executes heavy model stages sequentially: load one model, generate/save its outputs and metadata, release model references and CUDA cache, then continue. This is designed for the 4 GB RTX 3050 Laptop GPU. It does not intentionally keep multiple heavyweight pipelines resident.

## Status semantics

Each stage returns one of the following statuses:

- `PASS`: the stage's defined operation or validation completed.
- `FAIL`: an expected operation was attempted and failed.
- `SKIPPED`: an artifact or prerequisite was unavailable, or the selected profile intentionally omitted the operation.
- `PARTIAL`: a bounded/representative operation completed but did not cover the full underlying dataset or acceptance scope.

A missing checkpoint is not reported as `PASS`. A successful GAN sample-grid generation verifies the inference path, not semantic image quality. The Task 1 showcase is representative-sample validation and must not be confused with the original full COCO audit. The Gradio stage validates interface construction and configuration; the separate manual UI run is the evidence for interactive base/LoRA generation.

The process exit code is `0` only when every selected task passes. A selected task marked `SKIPPED` or `PARTIAL` returns a non-zero exit code so automation cannot mistake an incomplete full run for a successful validation. Tasks omitted intentionally with `--only` are reported as skipped but are excluded from the selected-task exit-code decision.


## Recorded full execution

The full CUDA run on 17 December 2026 completed all six stages with overall status `PASSED`:

- Run ID: `20261217_234017_eba77922`
- Device: CUDA, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)
- COCO audit stage: 19.43 s
- CLIP stage: 13.15 s
- V2 baseline GAN stage: 8.01 s
- V2 attention GAN stage: 0.34 s
- Base SD 1.5 + COCO LoRA stage: 54.86 s
- Gradio interface stage: 0.28 s

The runner generated `summary.md`, `summary.json`, environment details and a local HTML gallery. The exact gallery path is `outputs/project_showcase/20261217_234017_eba77922/gallery/index.html`. Generated outputs remain local and are not committed to Git.

## Acceptance and limitations

- Quick profile does not load large model weights or generate images.
- Full profile executes available stages and reports missing artifacts explicitly.
- Base SD 1.5 and COCO LoRA use identical prompt, seed, dimensions, scheduler, inference steps and guidance for paired generation.
- GPU-heavy stages run sequentially.
- Each run has a new output directory and a consolidated report/gallery.
- The runner is covered by unit tests in `tests/test_project_showcase.py`.
- The recorded full run is an integration demonstration, not a new model-quality benchmark or a substitute for the original full dataset audit.
