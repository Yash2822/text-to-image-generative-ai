# COCO Text-to-Image Generation: GANs, CLIP and Stable Diffusion

[![CI](https://github.com/Yash2822/text-to-image-generative-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Yash2822/text-to-image-generative-ai/actions/workflows/ci.yml)

A modular text-to-image engineering project built around the COCO 2017 image-caption dataset. The project implements and evaluates six connected work packages: dataset auditing, CLIP text processing, conditional GAN generation, an attention-enhanced GAN, Stable Diffusion 1.5 LoRA adaptation, and a Gradio inference application.

The repository deliberately preserves experimental outcomes, including models that did not improve on their baselines. The strongest current image-generation backend is the pretrained **Stable Diffusion 1.5 base model**. The COCO-trained LoRA remains available as an experimental comparison backend.

**Public source repository:** https://github.com/Yash2822/text-to-image-generative-ai  
**Latest published release:** [`v1.2.0`](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.2.0) (20 December 2026)  
**Published releases:** [`v1.0.0`](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.0.0) · [`v1.1.0`](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.1.0) · [`v1.2.0`](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.2.0)  
**v1.2.0 release commit:** `37dc5f88e65cfc21987b9fecef6ddda18be43596`  
**Application baseline reviewed for finalization:** `f0060fe24bd31489b891634a1e33ab3336eaa92d` (26 December 2026; PR #28 application changes).  
**CI-verified documentation baseline:** `4ffa872f9143c3a4ee4e47c7fd2ac2249a6112f8` (2 January 2027).  
**Latest verified main CI:** 383 tests passed on Windows and 383 on Ubuntu (2 January 2027; [run 53270270396](https://github.com/Yash2822/text-to-image-generative-ai/actions/runs/53270270396)); each platform reports one upstream FastAPI/OpenTelemetry deprecation warning.  
**Verified GPU inference:** Stable Diffusion 1.5 + PNDM generated a 512 × 512 image in 30.70 seconds on the RTX 3050 Laptop GPU; peak allocated VRAM was 1.17 GB.  

> **Research status:** The six implementation work packages have been developed and evaluated. The COCO GAN experiments did not achieve competitive semantic image quality, the attention variant did not outperform its baseline, and the COCO LoRA did not demonstrate an aggregate improvement over base SD 1.5. These findings are documented rather than hidden.

## Project at a glance

| Work package | Main implementation | Outcome |
|---|---|---|
| 1. COCO dataset audit | Annotation validation, image integrity checks, statistics, visualizations and representative samples | Train and validation splits audited; two non-positive-height training bounding boxes documented |
| 2. Text processing and CLIP | Caption preprocessing, CLIP tokenizer and frozen text encoder | Token embeddings have shape `(batch, 77, 512)` with finite values |
| 3. Conditional GAN | COCO-specific text-conditioned GAN, trainer, checkpointing and evaluation | Training/inference path implemented; semantic image quality remains inadequate |
| 4. Attention-enhanced GAN | Spatial self-attention variant with matched baseline evaluation | No demonstrated advantage over the baseline |
| 5. SD 1.5 COCO LoRA | Low-VRAM LoRA training, adapter export, inference and paired evaluation | Adapter trained; no aggregate improvement over base SD 1.5 demonstrated |
| 6. End-to-end application | Gradio Studio with base SD 1.5 and experimental COCO LoRA backends | Includes aspect-ratio presets, editable negative-prompt presets, prompt-token warnings, session history, downloads, ZIP export and exact regeneration; SD 2.1 is not supported |

## Internship task mapping

The internship portal numbers its six tasks differently from the repository's original work packages. See the [internship task alignment and evidence checklist](docs/internship_task_alignment.md) for the exact mapping, implementation references, recorded limitations and remaining submission evidence.

The COCO Text-GAN V2 now also has a prompt-driven inference command. It accepts new captions and runs CLIP tokenization, projected text embedding creation and GAN generation in one reproducible path. See [prompt-driven COCO Text-GAN inference](docs/coco_text_gan_inference.md).

```powershell
python scripts/generate_coco_text_gan.py `
  --checkpoint "$HOME\coco_text_gan_runs\<run-name>\checkpoint_latest.pt" `
  --prompt "A brown dog running through green grass" `
  --samples-per-prompt 2 `
  --seed 42 `
  --device auto `
  --output-dir "outputs\coco_text_gan\dog_prompt"
```

## Architecture

```mermaid
flowchart TD
    A[COCO 2017 images and annotations] --> B[Task 1: Audit and validation]
    B --> C[Task 2: Caption dataset and preprocessing]
    C --> D[CLIP tokenizer and frozen text encoder]
    D --> E[Task 3: COCO text-conditioned GAN]
    E --> F[Task 4: Spatial self-attention GAN]
    C --> G[Task 5: SD 1.5 COCO LoRA training]
    H[Pretrained SD 1.5 pipeline] --> I[Task 6: Gradio application]
    G --> J[COCO LoRA adapter]
    J --> I
    H --> I
    E --> K[Evaluation and experiment outputs]
    F --> K
    J --> K
    I --> L[Generated images, metadata and history]
```

**Important distinction:** The CLIP encoder used by the COCO GAN path produces token-level embeddings shaped `(B, 77, 512)`. Stable Diffusion 1.5 uses its own tokenizer and text encoder, with its own model-specific embedding contract. The two text paths are not interchangeable.

## Repository layout

```text
.
├── app/
│   ├── gradio_app.py
│   └── project_showcase.py
├── configs/
│   ├── base.yaml
│   ├── coco_caption.yaml
│   ├── sd_baseline.yaml
│   ├── sd15_coco_lora.yaml
│   └── showcase.yaml
├── data/
│   └── README.md
├── docs/
│   ├── task1_coco_audit.md
│   ├── coco_caption_pipeline.md
│   ├── coco_clip_integration_smoke_test.md
│   ├── coco_text_cgan_*.md
│   ├── coco_text_gan_v2_design.md
│   ├── coco_text_gan_inference.md
│   ├── internship_task_alignment.md
│   ├── sd15_coco_lora_implementation_notes.md
│   ├── task6_lora_integration.md
│   ├── six_task_showcase.md
│   └── legacy/
├── evaluation_results/
├── scripts/
│   ├── audit_coco_dataset.py
│   ├── smoke_test_*.py
│   ├── train_*.py
│   ├── generate_coco_text_gan.py
│   ├── evaluate_*.py
│   └── generate_*.py
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── inference/
│   ├── models/
│   ├── text/
│   ├── training/
│   └── utils/
└── tests/
```

Large datasets, trained checkpoints, model caches and run outputs are stored outside the repository. The checked-in `evaluation_results/` directory contains selected earlier shape-CGAN evaluation artifacts; not every experiment output is committed.

For local COCO directory layout, acquisition caveats and audit commands, see the [data directory guide](data/README.md).

## Environment setup

The project was developed on Windows with Python 3.10 and an NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM. CPU execution is supported by several components, but diffusion generation and model training are substantially slower without CUDA.

Create and activate a virtual environment:

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a PyTorch build that matches the machine's CUDA driver/runtime using the official PyTorch installation selector. PyTorch is intentionally not pinned in `requirements.txt`, because CPU and CUDA builds differ by machine.

Then install the project dependencies:

```powershell
pip install -r requirements.txt
pip install -r requirements-sd-lora.txt
pip install -e .
```

Verify the environment:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
python -m pytest tests/ -q
```

The requirements files use bounded compatibility ranges rather than a complete lock file. PyTorch is installed separately for the selected CPU/CUDA profile. For strict reproduction, capture the environment with `pip freeze` and record the PyTorch/CUDA build, GPU model and resolved model revision.

## Dataset setup

The COCO 2017 dataset is not included in this repository. Download the COCO 2017 images and annotations separately and update `configs/coco_caption.yaml`.

The current Windows configuration expects paths similar to:

```yaml
coco:
  annotation_dir: "%USERPROFILE%/fiftyone/coco-2017/raw"
  train_image_dir: "D:/datasets/coco-2017/train2017"
  validation_image_dir: "%USERPROFILE%/fiftyone/coco-2017/validation/data"
  image_size: 256
  image_range: zero_one
  text_model_name: openai/clip-vit-base-patch32
  batch_size: 4
  num_workers: 0
  pin_memory: false
  max_caption_length: 77
```

Change the paths to match the local installation. `num_workers: 0` is deliberate for the Windows memory-constrained workflow; increase it only after benchmarking.

### Task 1: Audit COCO

Audit the validation split:

```powershell
python scripts/audit_coco_dataset.py
```

Audit the training split with explicit paths:

```powershell
python scripts/audit_coco_dataset.py `
  --split train `
  --data-root "$env:USERPROFILE\fiftyone\coco-2017\raw" `
  --instances "$env:USERPROFILE\fiftyone\coco-2017\raw\instances_train2017.json" `
  --captions "$env:USERPROFILE\fiftyone\coco-2017\raw\captions_train2017.json" `
  --images "D:\datasets\coco-2017\train2017"
```

A limited image scan or a run that skips decoding is diagnostic, not a complete passing audit. See [Task 1 audit notes](docs/task1_coco_audit.md).

### Task 2: Validate CLIP text processing

```powershell
python scripts/smoke_test_coco_text_encoder.py --split both --device auto
```

Expected token IDs and attention masks: `(batch_size, 77)`. Expected frozen CLIP token embeddings: `(batch_size, 77, 512)`.

See [COCO/CLIP smoke test](docs/coco_clip_integration_smoke_test.md).

### Tasks 3 and 4: Train/evaluate the COCO GAN variants

The V1 trainer supports `baseline` and `attention` architectures:

```powershell
python scripts/train_coco_text_cgan.py --architecture baseline --run-name baseline-pilot --max-steps 1000 --batch-size 2 --base-channels 16 --seed 42 --device auto
python scripts/train_coco_text_cgan.py --architecture attention --run-name attention-pilot --max-steps 1000 --batch-size 2 --base-channels 16 --seed 42 --device auto
```

The V2 trainer requires the architecture and run name:

```powershell
python scripts/train_coco_text_gan_v2.py --architecture baseline --run-name v2-baseline --max-steps 10000 --batch-size 2 --base-channels 16 --seed 42 --device auto
python scripts/train_coco_text_gan_v2.py --architecture attention --run-name v2-attention --max-steps 10000 --batch-size 2 --base-channels 16 --seed 42 --device auto
```

These are example commands, not recommendations to retrain the frozen final experiments. Existing run outputs and checkpoints are stored outside Git. On a 4 GB GPU, use conservative batch/channel settings and verify memory before increasing them.

The GAN work uses spatial self-attention in feature maps. It is not CLIP-token cross-attention. Refer to [Task 3 integration](docs/coco_text_cgan_integration.md), [GAN training](docs/coco_text_cgan_training.md), [Task 4 attention design](docs/coco_text_cgan_attention.md), and [V2 design](docs/coco_text_gan_v2_design.md).

### Task 5: Train, generate and evaluate the SD 1.5 COCO LoRA

Training command:

```powershell
python scripts/train_sd15_coco_lora.py --config configs/sd15_coco_lora.yaml
```

The committed config uses a bounded COCO subset and low-VRAM settings. The final reported run used 5,000 image-caption pairs, 256-pixel training resolution, batch size 1, rank 4, alpha 4 and 2,000 training steps.

Generate with an existing adapter:

```powershell
python scripts/generate_sd15_coco_lora.py `
  --adapter-dir "$HOME\sd_lora_runs\sd15_coco_lora\adapter" `
  --prompt "a brown dog running through a grassy field" `
  --seed 42
```

Run the paired evaluation:

```powershell
python scripts/evaluate_sd15_coco_lora.py `
  --adapter-dir "$HOME\sd_lora_runs\sd15_coco_lora\adapter"
```

See the [Task 5 LoRA implementation notes](docs/sd15_coco_lora_implementation_notes.md) and the detailed [SD 1.5 COCO LoRA guide](SD15_COCO_LORA_README.md).

### Reference path: reproduce the working ElevanceSkills SD 1.5 inference setup

The public ElevanceSkills reference uses the unmodified Stable Diffusion 1.5 checkpoint at 512x512, 25 steps and guidance scale 7.5. Use the source-matched PNDM preset with the project's safer sequential CPU offloading wrapper:

```powershell
python -m scripts.smoke_test_sd `
  --config configs/elevance_sd15_reference.yaml `
  --prompt "a red sports car driving along a winding mountain road, cinematic photography" `
  --steps 25 `
  --guidance-scale 7.5 `
  --width 512 `
  --height 512 `
  --seed 42
```

See [the ElevanceSkills reference-path review](docs/elevance_sd15_reference.md) for the repository comparison and reasons the unrelated Digimon LoRA and proof-of-concept GAN checkpoints are not used.

### Text-to-Image Studio: session library and controls

The Gradio application includes aspect-ratio presets and custom dimensions, editable negative-prompt presets, live prompt-token warnings, downloadable per-image history, exact regeneration from recorded settings, per-browser-session output folders and ZIP export. Clearing the in-browser gallery does not delete saved files.

Generated assets are stored under `outputs/elevance_sd15_reference/sessions/<session-id>/`, with PNG, readable TXT metadata and machine-readable JSON metadata. Run `python -m app.gradio_app` to launch the Studio.

### Task 6: Run the Gradio application

The supported backends are:

1. **Stable Diffusion 1.5 (Recommended)**, the unmodified pretrained base model.
2. **Stable Diffusion 1.5 + COCO LoRA (Experimental)**, which loads the separately trained adapter.

SD 2.1 is not offered by the current application.

Set the adapter directory before importing/starting the application:

```powershell
$env:SD15_COCO_LORA_ADAPTER_DIR = "$HOME\sd_lora_runs\sd15_coco_lora\adapter"
python -m app.gradio_app
```

The app defaults to the verified `configs/elevance_sd15_reference.yaml` preset (Stable Diffusion 1.5, PNDM). Override it explicitly when comparing another scheduler/configuration:

```powershell
python -m app.gradio_app --config configs/sd_baseline.yaml
```

The prompt panel includes example prompts and a live CLIP token counter for both positive and negative prompts. It warns when text exceeds the Stable Diffusion 1.5 77-token limit and will be truncated.

The app uses a single shared pipeline, releases the previous backend before switching, serializes model/generation work, and bounds the Gradio queue. Public sharing is disabled by default. To create a temporary public Gradio link for a demonstration, explicitly run:

```powershell
python -m app.gradio_app --share
```

Without `--share`, the app remains local-only:

```powershell
python -m app.gradio_app
```

A Gradio share link is a temporary tunnel to the application running on your machine. It is not permanent hosting, and the application must remain running for the link to work. Do not use this mode for sensitive prompts, private images or confidential data. The LoRA backend fails visibly when the adapter directory or weights are unavailable.

For the 4 GB RTX 3050, use 512×512 images, moderate inference steps, and one generation at a time. Sequential CPU offloading reduces GPU memory pressure at the cost of speed. See [Task 6 integration notes](docs/task6_lora_integration.md).

## Final application and verification status

The latest application changes were merged through PRs #19, #26, #27 and #28. The Gradio Studio has separate Create and History & Downloads workspaces, aspect-ratio presets, editable negative-prompt presets, positive/negative prompt token warnings, individual image downloads, per-session output folders, JSON/TXT metadata, session ZIP export and exact regeneration from recorded settings.

The project owner subsequently completed browser acceptance for an individual PNG download and the complete session ZIP download/extraction, in addition to confirming regeneration. The history index is kept in the active Gradio session and is not automatically reconstructed after a server restart; image and metadata files persist on disk. See the 2 January 2027 submission addendum for the latest evidence archive and submission status.

The CI workflow validates the application and callback contracts using mocks. It does not run diffusion generation or assess image quality. The separate RTX 3050 smoke test verifies real Stable Diffusion 1.5 inference with PNDM, FP16 and sequential CPU offloading.

Five open Dependabot PRs (#20-#24) update Gradio, PyYAML, PEFT, Matplotlib and Pillow. No Actions runs were found for their PR head commits during the 29 December 2026 review. They are maintenance candidates, not part of the completed internship work, and should not be merged without a fresh CI run.

## Six-task project showcase

The Showcase Runner demonstrates the six work packages sequentially and writes a timestamped report and image gallery. It does not train models or overwrite prior runs.

```powershell
# Quick preflight: configs, code imports, local artifact presence and Gradio construction.
# No model weights are loaded and no images are generated.
python -m app.project_showcase --profile quick

# Full demonstration using the configured COCO data, GAN checkpoints and SD adapter.
python -m app.project_showcase --profile full --device cuda

# Run only selected stages while debugging.
python -m app.project_showcase --profile quick --only 1,2,6

# Build the report first, then launch the Gradio app.
python -m app.project_showcase --profile full --device cuda --launch-ui
```

Before running the full profile, configure the exact COCO Text-GAN V2 baseline and attention checkpoint paths in `configs/showcase.yaml`, under `artifacts.gan_baseline_checkpoint` and `artifacts.gan_attention_checkpoint`. The runner does not guess between experiment runs. The LoRA adapter defaults to `%USERPROFILE%\sd_lora_runs\sd15_coco_lora\adapter` or the `SD15_COCO_LORA_ADAPTER_DIR` environment variable.

The full profile checks a deterministic sample of 128 COCO training images and 128 validation images by default. Set `showcase.image_checks: 0` or pass `--image-checks 0` to decode every image in both configured splits. It then validates CLIP embeddings, generates matched fixed-seed samples from the V2 baseline and attention GANs, generates paired Base SD 1.5/COCO LoRA images when the adapter is available, and constructs the Gradio interface. The stages run sequentially to limit GPU memory use on a 4 GB device.

Every stage is reported as `PASS`, `FAIL`, `SKIPPED` or `PARTIAL`. Missing GAN checkpoints are skipped, not counted as successful. A successful generation demonstrates that inference executes; it does not claim that the GAN or LoRA improves image quality. Reports and images are written to `outputs/project_showcase/<run-id>/`, including `summary.json`, `summary.md`, `environment.json` and `gallery/index.html`.

See [Six-Task Showcase Runner](docs/six_task_showcase.md) for checkpoint setup, status semantics, resource behavior and output details.


## Recorded end-to-end demonstration

The full Showcase Runner execution recorded on 17 December 2026 completed all six stages successfully:

| Stage | Result | Evidence |
|---|---|---|
| COCO data audit | PASS | Train/validation structures checked and representative images decoded |
| CLIP processing | PASS | Tokenization and finite text embeddings validated |
| COCO GAN V2 baseline | PASS | EMA checkpoint loaded and fixed-seed sample grid generated |
| Attention GAN V2 | PASS | EMA checkpoint loaded and fixed-seed sample grid generated |
| SD 1.5 + COCO LoRA | PASS | Matched Base/LoRA generation completed |
| Gradio application | PASS | Interface constructed; backend registry and serialized queue checked |

Run ID: `20261217_234017_eba77922`. The run output is local under `outputs/project_showcase/` and is not committed because generated artifacts are excluded from Git. Task 1 uses representative samples in this demonstration; consult the original COCO audit report for the full dataset audit.

## Evaluation summary

The following are the recorded project results, not universal claims about these model families.

| Experiment | Recorded result | Interpretation |
|---|---:|---|
| COCO Text-GAN V2 baseline | Mean CLIP cosine 0.22475 | Experimental baseline |
| COCO Text-GAN V2 attention | Mean CLIP cosine 0.2016375 | Lower than baseline; attention benefit not demonstrated |
| Base SD 1.5 | Mean CLIP cosine 0.3142789351 | Better aggregate score in the paired evaluation |
| SD 1.5 + COCO LoRA | Mean CLIP cosine 0.3100747857 | 0.0042041494 lower than base; no overall improvement demonstrated |

The LoRA comparison used 8 prompts × 4 seeds per model, 25 inference steps, 512×512 resolution and guidance scale 7.5, producing 32 images per model. Four prompts favoured LoRA and four favoured base SD 1.5. CLIP similarity is an alignment proxy, not a complete measure of perceptual quality, realism, diversity, object count or compositional correctness. The sample is small and the score difference should not be overstated.

## Testing

The recorded Windows hardware-environment regression run on **17 December 2026** completed with 349 tests passing in 28.07 seconds.

The GitHub Actions workflow runs the complete automated suite on both Ubuntu and Windows using Python 3.10 and CPU PyTorch. It installs the Task 5 LoRA dependencies, runs `pip check`, imports the model/application dependencies and verifies both application command-line entry points. The main-branch run after PR #14 merged on 20 December 2026 completed with **355 passed on Ubuntu and 355 passed on Windows** ([run 50608965396](https://github.com/Yash2822/text-to-image-generative-ai/actions/runs/50608965396)). See the [live workflow history](https://github.com/Yash2822/text-to-image-generative-ai/actions/workflows/ci.yml).

The test environment selects Matplotlib's non-interactive Agg backend through `tests/conftest.py`, so plotting tests do not depend on a working local Tk/Tcl installation. This setting is test-only and does not change the application's normal plotting backend.

The full Showcase Runner run `20261217_234017_eba77922` completed with all six stages marked `PASS` on the RTX 3050 Laptop GPU. Task 1 in that showcase used representative image samples; it did not repeat the full COCO audit.

A green unit-test suite does not replace a full COCO dataset audit, GPU inference checks, or evaluation of generated-image quality. Record the Python, PyTorch, CUDA and GPU versions when reproducing the target-machine run.
## Reproducibility and limitations

- The COCO dataset and model weights are not redistributed in this repository.
- The exact model revision should be pinned for future reproducibility; a `null` revision uses the current model repository revision.
- CUDA/PyTorch versions and GPU kernels may prevent bit-for-bit reproduction across machines.
- The GAN results demonstrate implementation and experimentation, not production-quality image generation.
- The attention GAN did not outperform its matched baseline in the recorded eight-prompt evaluation.
- The COCO LoRA did not demonstrate an aggregate improvement over base SD 1.5 in the recorded evaluation.
- Generated images, run directories, checkpoints and adapter files should remain outside Git.
- The app's GAN experiments remain in the report and training/evaluation scripts rather than the live model selector because their semantic generation quality is inadequate.

## Final engineering report

The full technical report is available as both a readable Markdown source and a PDF suitable for internship submission:

- [Final Engineering Project Report - original PDF (18 December 2026)](docs/Final_Project_Report_Text_to_Image_Generation.pdf)
- [Final Engineering Report Publication Addendum (PDF, 20 December 2026)](docs/Final_Engineering_Report_Publication_Addendum_20Dec2026.pdf)
- [Final Engineering Project Report (updated Markdown source, 20 December 2026)](docs/final_project_report.md)

The 18 December PDF is retained as the original report snapshot. Read the 20 December publication addendum with it; the Markdown report source carries the updated delivery-status section.

## Release status and extension boundary

The six assigned work packages are implemented and evaluated. The supplementary Six-Task Showcase Runner is included in this repository because it demonstrates and validates those same six work packages; it does not introduce a seventh model-development task. PR #11 contains the final project stabilization changes; PR #12 synchronizes the delivery documentation, PR #13 corrects earlier CI references, and PR #14 updates the publication addendum.

All three GitHub Releases are published:

- [`v1.0.0`](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.0.0): six-task implementation. The existing tag points to commit `8f6ffe2416316fdb5fb196ee743617b47571ed25`.
- [`v1.1.0`](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.1.0): Six-Task Showcase Runner. The existing tag points to commit `55461c313a2c26863afd8b7c3b986ca696d7ae82`.
- [`v1.2.0`](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.2.0): opt-in temporary Gradio sharing and application/documentation improvements. The tag points to immutable release commit `37dc5f88e65cfc21987b9fecef6ddda18be43596`.

The v1.2.0 tag is an immutable release snapshot. Documentation and maintenance commits may advance `main` without moving or retagging the published release. The protected `main` branch contains the completed project plus subsequent documentation and maintenance follow-ups. Keep model weights, generated artifacts and COCO data outside Git. The Model Comparison Lab and a controlled LoRA V2 investigation remain intentionally deferred until after the internship submission so the assessed scope remains focused and the validated baseline stays reproducible.
