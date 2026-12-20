# Six-Task Showcase Runner

The Showcase Runner provides one reproducible entry point for demonstrating the six project tasks. It is a validation and inference tool, not a training orchestrator. It never starts training jobs.

## Commands

Run from the repository root with the project virtual environment activated.

```powershell
# Quick preflight: paths, imports, checkpoint/adapter presence and Gradio construction.
# It does not download model weights or generate images.
python -m app.project_showcase --profile quick

# Full demonstration using local COCO data, existing checkpoints and model weights.
python -m app.project_showcase --profile full --device cuda

# Run a subset while debugging.
python -m app.project_showcase --profile quick --only 1,2,6

# Full demonstration followed by the Gradio UI.
python -m app.project_showcase --profile full --device cuda --launch-ui
```

The full profile loads models sequentially. On the RTX 3050 Laptop GPU with 4 GB VRAM it can take several minutes, especially for Stable Diffusion. Do not run another GPU-heavy process concurrently.

## Configure the COCO GAN checkpoints

The V2 baseline and attention runs are stored outside Git. Set their exact checkpoint paths in `configs/showcase.yaml`:

```yaml
artifacts:
  gan_baseline_checkpoint: "C:/Users/<user>/coco_text_gan_runs/<baseline-run>/checkpoint_latest.pt"
  gan_attention_checkpoint: "C:/Users/<user>/coco_text_gan_runs/<attention-run>/checkpoint_latest.pt"
```

Alternatively use `--gan-baseline-checkpoint` and `--gan-attention-checkpoint`, or set environment variables `COCO_TEXT_GAN_V2_BASELINE_CHECKPOINT` and `COCO_TEXT_GAN_V2_ATTENTION_CHECKPOINT`.
To locate the existing V2 checkpoint files on Windows before configuring them, run:

```powershell
Get-ChildItem "$HOME\coco_text_gan_runs" -Filter checkpoint_latest.pt -Recurse -File |
    Select-Object FullName, Length
```

Use the exact baseline and attention run folders that correspond to the frozen 10,000-step experiments. Do not select a pilot checkpoint merely because it is newer or has the same filename.

The runner validates checkpoint format and the architecture label. It loads the EMA generator weights, not the optimizer/training state. It does not guess between multiple runs. If either checkpoint is missing or not configured, that task is marked `SKIPPED` rather than falsely reported as passed.

## Six stages

| Task | Full-profile behavior |
|---|---|
| 1. COCO data audit | Loads and validates train/validation instance and caption annotations, then decodes a deterministic sample of images from both splits. `--image-checks 0` decodes every image in both configured splits. A sample run is explicitly labelled as representative, not as a complete re-audit. |
| 2. CLIP text pipeline | Loads the configured tokenizer and frozen token-level CLIP text encoder, validates embedding shape, finite values and frozen-gradient behavior. |
| 3. Conditional GAN | Loads the configured COCO Text-GAN V2 baseline EMA checkpoint and generates a fixed-seed sample grid. |
| 4. Attention GAN | Loads the configured attention EMA checkpoint and generates a grid using the same prompts and seed as Task 3. |
| 5. Diffusion and LoRA | Generates one Base SD 1.5 image and, when adapter files exist, one COCO LoRA image with identical prompt, seed, scheduler, dimensions, steps and guidance. The base pipeline is released before LoRA is loaded. |
| 6. Gradio application | Constructs the current Gradio Blocks interface, validates its Base SD 1.5/COCO LoRA choices and the bounded single-concurrency queue. `--launch-ui` launches the interface only after reports are written. |

The separate legacy 64x64 shape-CGAN remains available through its existing `scripts/generate_cgan_samples.py` workflow. Tasks 3 and 4 in the showcase refer to the COCO text-conditioned V2 baseline/attention experiments, which are the paired models evaluated in this project.

## Profiles and statuses

- `quick`: validates config paths, imports, model/adapter artifact presence and Gradio construction. No model checkpoints are loaded, no Hugging Face weights are downloaded, and no images are generated.
- `full`: executes real data checks and model inference using existing artifacts.
- `PASS`: the declared operation completed successfully. For a generator, this means inference worked, not that the resulting image is high quality.
- `FAIL`: a configured operation was attempted and failed.
- `SKIPPED`: a prerequisite is missing or a task was excluded by `--only`.
- `PARTIAL`: a composite task completed some checks but skipped another required subcheck, for example Base SD generated successfully while the LoRA adapter was unavailable.
- `INTERRUPTED`: the user stopped the run. Previously completed artifacts and the partial report are retained.

The overall result is `PASSED`, `COMPLETED_WITH_SKIPS`, or `FAILED`. Skipped tasks do not silently become passes.

The process exit code is `0` only when every selected task passes. A selected `SKIPPED` or `PARTIAL` task returns `1`; a user interruption returns `130`; a startup/configuration error returns `2`. Tasks excluded with `--only` remain visible as skipped in the report but do not fail the selected subset.


## Output layout

Each run is written to a unique, timestamped directory. Existing runs are never overwritten.

```text
outputs/project_showcase/<run-id>/
    environment.json
    summary.json
    summary.md
    dataset/
    clip/
    gan_baseline/
    gan_attention/
    diffusion/
        base/
        coco_lora/
    gradio/
    gallery/index.html
```

The HTML gallery displays generated PNG/JPEG/WebP images and links to the machine-readable and Markdown summaries. Metadata includes prompts, seeds, settings, checkpoint paths, package versions and device information. No tokens or environment secrets are recorded.

## Resource and reproducibility behavior

- No training or fine-tuning is started.
- GAN samples use the same fixed prompts and seed for baseline and attention checkpoints.
- Base SD and LoRA use matched generation settings and the same fixed seed.
- Models are loaded one at a time; the runner attempts to release Python and CUDA memory after each stage.
- Full mode uses a representative COCO image check by default (`image_checks: 128` per split). Use `--image-checks 0` only when you intentionally want to decode all configured training and validation images.
- A fresh output directory is created for each run.
- CLIP cosine or visual quality is not inferred from successful generation. The project report's prior evaluation findings remain authoritative.
- A complete showcase run is not a replacement for the automated test suite or the original full COCO dataset audit.

## Known prerequisite

The audit bundle used to build this runner did not contain the external COCO Text-GAN V2 baseline and attention checkpoint paths. Configure those paths before expecting Tasks 3 and 4 to run. The SD LoRA adapter is also external to Git and must exist at the configured adapter path. The runner records missing assets as skipped.
