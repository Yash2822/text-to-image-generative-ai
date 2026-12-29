# Learn to Build Real-Time Text-to-Image Generator - Gen AI (v2)
## Final Engineering Project Report
### COCO-Based Text-to-Image Generation Using Conditional GANs, CLIP and Stable Diffusion

**Prepared by:** Yash Nikam  
**Program:** ElevanceSkills Internship Program

**Project status:** Completed six-task implementation with successful full showcase execution  
**Project release:** v1.2.0 (published GitHub release; immutable tag target `37dc5f88`, 20 December 2026)  
**Primary environment:** Windows, Python 3.10, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)  
**Dataset:** MS COCO 2017  
**Historical Windows GPU regression:** 349 passed in 28.07 seconds (17 December 2026)  
**Latest main commit:** `f0060fe24bd31489b891634a1e33ab3336eaa92d` (26 December 2026)  
**Latest cross-platform CI:** 383 passed on Windows and 383 on Ubuntu (26 December 2026; [run 51975700338](https://github.com/Yash2822/text-to-image-generative-ai/actions/runs/51975700338))  
**Full showcase run:** All six stages passed (17 December 2026)  
**Final application update:** Gradio Studio session-library improvements merged in PR #28

---

## Abstract

This project develops a modular text-to-image experimentation and inference system using the MS COCO 2017 image-caption dataset. The work is organized into six implementation packages: (1) COCO dataset auditing and data validation, (2) caption preprocessing and CLIP text encoding, (3) a COCO-specific conditional generative adversarial network (GAN), (4) a spatial self-attention GAN variant, (5) parameter-efficient Stable Diffusion 1.5 adaptation through LoRA, and (6) a Gradio application that exposes the pretrained base diffusion model and the experimental COCO LoRA adapter.

The project emphasizes software engineering under constrained hardware, including modular model/data boundaries, deterministic sampling, checkpoint validation and resumption, low-memory model loading, unit tests, metadata capture and paired evaluation. The principal research finding is that successful implementation does not guarantee improved generative quality. The COCO GAN variants did not reach adequate semantic image quality, spatial self-attention did not outperform the matched GAN baseline in the recorded evaluation, and the trained COCO LoRA did not demonstrate an aggregate improvement over the pretrained Stable Diffusion 1.5 model. Consequently, the application retains base SD 1.5 as its recommended backend and presents COCO LoRA as experimental.

The historical target-machine Windows regression after the Matplotlib Agg test-backend correction and Showcase Runner integration completed with **349 passed in 28.07 seconds**. The later main-branch CI run after the final Gradio Studio upgrade completed with **383 passed on Windows and 383 passed on Ubuntu**. The Showcase Runner's full profile completed all six stages on the target RTX 3050 Laptop GPU. Its Task 1 demonstration used representative COCO image samples; it did not repeat the original full-dataset audit. The report distinguishes that demonstration from the original full audit evidence.

---

## 1. Introduction

Text-to-image generation maps a natural-language description to a synthesized image. This project studies two broad implementation families:

- Conditional GANs, in which a generator synthesizes images conditioned on text-derived features and a discriminator learns image realism and, in later variants, image-text compatibility.
- Latent diffusion, using pretrained Stable Diffusion 1.5 with a parameter-efficient LoRA adapter trained on a bounded subset of COCO image-caption pairs.

The work began with data quality and preprocessing, then progressively developed text-conditioning, GAN experiments, diffusion adaptation and an end-user interface. The project was implemented as a modular Python codebase rather than a single notebook so that data loading, model definitions, training, inference and evaluation could be tested independently.

### 1.1 Objectives

1. Audit COCO annotations and image files before model development.
2. Build a reusable image-caption data pipeline.
3. Produce reliable tokenized caption inputs and frozen CLIP text embeddings.
4. Implement and evaluate a text-conditioned GAN baseline.
5. Add spatial self-attention and compare it against the matched baseline.
6. Train a low-VRAM Stable Diffusion 1.5 LoRA adapter using COCO captions.
7. Integrate base SD 1.5 and the LoRA adapter into one Gradio application.
8. Preserve experiment configurations, checkpoints and results sufficiently for repeatable analysis.

### 1.2 Scope and non-goals

This is an engineering and experimental project, not a claim of state-of-the-art image generation. The project does not claim that the GANs produce production-quality images or that the COCO LoRA is better than the unmodified base model. The project does not include a full web deployment, distributed training, a multi-user GPU serving architecture, or a comprehensive benchmark suite such as GenEval/TIFA.

---

## 2. Dataset and audit

### 2.1 COCO 2017

The project uses the COCO 2017 training and validation splits. The dataset provides image records, object categories, bounding-box annotations and natural-language captions. The code keeps instance annotations and caption annotations separate and joins them through image IDs.

The audited dataset statistics recorded during the project were:

| Split | Images | Categories | Object annotations | Captions |
|---|---:|---:|---:|---:|
| Train 2017 | 118,287 | 80 | 860,001 | 591,753 |
| Validation 2017 | 5,000 | 80 | 36,781 | 25,014 |

The caption dataset is indexed by caption annotation, not unique image. An image with multiple captions therefore contributes multiple image-caption training rows.

### 2.2 Audit and validation design

The data module validates:

- Required annotation JSON files and top-level structures.
- Presence and uniqueness of record IDs.
- Image-to-annotation, image-to-caption and annotation-to-category references.
- Image dimensions and file path safety.
- Image file presence, decoding and consistency with metadata.
- Bounding-box structure and positive dimensions.
- Caption record validity and non-empty text.

The audit distinguishes errors, warnings and incomplete runs. A limited image scan or a run that skips decoding is not reported as a complete pass. The original COCO files were not modified to remove anomalies.

### 2.3 Observed anomalies

The training audit identified two bounding-box records with non-positive height. These were documented rather than silently edited. Such records do not invalidate the broader caption-generation dataset, but they remain relevant when interpreting detection-style annotations.

### 2.4 Outputs

The audit runner writes human-readable and machine-readable reports, exploratory plots, representative image samples and sample metadata. Output directories are split-specific to avoid one split overwriting the other.

**Task 1 conclusion:** The dataset audit and the reusable data-validation code are complete for the project's current image-caption use case. The source dataset remains an external dependency and is not included in the repository.

---

## 3. Text preprocessing and CLIP encoding

### 3.1 Preprocessing and tokenization

Captions are validated and normalized by stripping outer whitespace while preserving the underlying caption wording. The CLIP tokenizer pads/truncates to a maximum sequence length of 77 tokens and returns token IDs and attention masks.

For the selected checkpoint `openai/clip-vit-base-patch32`, the expected tensor contracts are:

- Token IDs: `(B, 77)`
- Attention mask: `(B, 77)`
- Token-level hidden states: `(B, 77, 512)`

### 3.2 Frozen text encoder

The CLIP text encoder is loaded in evaluation mode with frozen parameters. Its outputs are checked for finite values and the expected dimensions. The COCO DataLoader collator returns tokenized text in a structure that can be passed directly to the encoder.

The project handles an important PyTorch boundary: the encoder's `inference_mode()` output cannot be saved for backward by trainable downstream layers. The GAN trainer moves the embeddings to the target device and creates a detached clone before using them in trainable conditioning layers.

### 3.3 Data pipeline

The caption data pipeline:

- Creates one row per valid image-caption pair.
- Opens and transforms images lazily.
- Preserves aspect ratio using resize-and-pad rather than geometric stretching or center cropping.
- Supports `[0, 1]` and `[-1, 1]` image ranges.
- Uses deterministic data-loader seeding and optional sampler injection.
- Defaults to `num_workers=0`, which is conservative for Windows and the machine's memory constraints.

### 3.4 Scope distinction

The CLIP encoder used by the GAN path produces 512-dimensional token features. Stable Diffusion 1.5 uses its own tokenizer and text encoder with its own expected embedding shape. The project's CLIP text embeddings are not injected directly into the Stable Diffusion pipeline.

**Task 2 conclusion:** The COCO image-caption loading path, text preprocessing, CLIP tokenization and frozen text encoding were implemented and smoke-tested.

---

## 4. Conditional GAN development

### 4.1 Legacy shape CGAN

The repository preserves an earlier 64×64 grayscale class-conditioned GAN for circles, squares and triangles. It uses integer class labels, a generator and discriminator, plus a shape classifier and evaluation scripts. This path is distinct from the COCO text-conditioned model.

### 4.2 COCO text-conditioned GAN

The COCO model is implemented separately because the data and conditioning contracts differ from the legacy shape CGAN. It generates 256×256 RGB images conditioned on caption features.

The initial COCO baseline uses:

- Frozen CLIP token-level features.
- Masked mean pooling so padding tokens do not contribute to the global caption vector.
- Text-conditioned feature modulation in the generator.
- A projection-style discriminator combining an image realism score with compatibility between visual features and projected text features.

This is a global-vector conditioning design. It does not perform token-to-image cross-attention.

### 4.3 Training infrastructure

The controlled training path includes deterministic sampling, fixed validation prompts, checkpoint format/signature validation, optimizer state, random-number-generator state capture, atomic checkpoint writes and resumable training. Run configurations, per-step metrics, sample grids and checkpoints are written outside the Git repository by default.

### 4.4 Conditioning diagnostics

The earlier pilots exposed a weakness: the discriminator could distinguish real and generated images more effectively than it could distinguish correctly matched and mismatched real image-caption pairs. An explicit mismatched-caption negative was added:

1. Real image with its matching caption: positive.
2. Generated image with the matching caption: negative.
3. Real image with a caption from a different image: negative.

The mismatch construction uses image IDs to avoid treating another caption for the same image as a negative. This provides an explicit image-text compatibility signal, but it does not by itself guarantee that the generator learns high-quality semantics.

### 4.5 V2 architecture

The V2 model added a stronger cross-modal alignment objective:

- A projected CLIP text embedding conditions the generator.
- A frozen CLIP vision tower provides image embeddings.
- Global and patch-level adversarial objectives model image realism at different scales.
- A discriminator-space image-text matching objective and a multi-positive contrastive objective address text compatibility.
- GroupNorm avoids batch-dependent running statistics at small batch sizes.
- Spectral normalization supports discriminator stability.
- An exponential moving average (EMA) generator is used for sample evaluation.

The V2 design still uses global text conditioning, not token-level cross-attention.

### 4.6 Outcome

The COCO GAN software path is implemented and executable, but generated samples did not reach adequate semantic image quality. Loss curves and completed training steps are not sufficient evidence of successful image generation. The report therefore distinguishes software/training completion from model-quality success.

**Task 3 conclusion:** Conditional GAN implementation, training and evaluation paths are complete. Semantic image-generation quality remains a limitation.

---

## 5. Attention-enhanced GAN

### 5.1 Attention design

Task 4 adds spatial self-attention to the COCO GAN feature maps. It does not add cross-attention over CLIP tokens.

The self-attention block uses queries at the full feature-map resolution and keys/values from a 2× average-pooled feature map. This reduces the attention matrix size by a factor of four. Its residual scale is initialized to zero, so the attention block initially behaves as an identity operation.

For the documented 256×256 architecture:

- Generator attention is applied at 32×32 feature resolution.
- Discriminator attention is applied at 16×16 feature resolution.

The attention and baseline variants share the same data path and training interface.

### 5.2 Evaluation result

The recorded V2 comparison produced:

| Model | Mean CLIP cosine |
|---|---:|
| V2 baseline | 0.22475 |
| V2 spatial self-attention | 0.2016375 |

The baseline won on all eight evaluation prompts. On this experiment, the addition of spatial self-attention did not improve the CLIP-based alignment measure.

### 5.3 Interpretation

The result does not prove that self-attention is generally harmful. It shows that this implementation, training setup and evaluation protocol did not demonstrate a benefit. Possible factors include optimization difficulty, limited training resources, model capacity, objective interactions and the small evaluation prompt set.

**Task 4 conclusion:** The spatial self-attention variant is implemented and evaluated. An advantage over the baseline was not demonstrated, so the attention model is retained as an experimental result rather than promoted as the preferred generator.

---

## 6. Stable Diffusion 1.5 COCO LoRA

### 6.1 Objective

Task 5 adapts pretrained Stable Diffusion 1.5 to a bounded COCO image-caption subset using LoRA rather than full-model fine-tuning. The goal is to explore domain adaptation while keeping training feasible on a 4 GB GPU.

### 6.2 Training design

The pipeline:

1. Selects a seeded subset of COCO image-caption rows.
2. Precomputes VAE latents and frozen text-encoder embeddings in separate memory-bounded stages.
3. Releases the VAE and text encoder from the GPU before UNet training.
4. Injects trainable LoRA adapters into the UNet attention projections.
5. Trains only the LoRA parameters using the diffusion noise/velocity prediction objective.
6. Saves checkpoints and random-number-generator/sampler state for validation and resumption.

The adapter is applied to UNet attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`). This is not full UNet fine-tuning and does not train text-encoder LoRA weights.

### 6.3 Recorded training configuration

| Parameter | Value |
|---|---:|
| Base model | Stable Diffusion 1.5 |
| COCO caption-image rows | 5,000 |
| Training resolution | 256×256 |
| Batch size | 1 |
| LoRA rank | 4 |
| LoRA alpha | 4 |
| Training steps | 2,000 |
| Trainable LoRA parameters | 797,184 |
| Precision | FP16 |
| Gradient checkpointing | Enabled |

The recorded run completed in approximately 1,376.15 seconds (22 minutes, 56 seconds), with peak allocated CUDA memory of approximately 1,759.2 MiB on the RTX 3050 Laptop GPU.

### 6.4 Paired evaluation

The evaluation generated 32 images per model using eight prompts and four seeds, with matched generation settings:

- 512×512 output.
- 25 inference steps.
- Guidance scale 7.5.
- Four fixed seeds per prompt.

Recorded mean CLIP cosine scores:

| Backend | Mean CLIP cosine |
|---|---:|
| Base SD 1.5 | 0.3142789351 |
| SD 1.5 + COCO LoRA | 0.3100747857 |
| LoRA minus base | −0.0042041494 |

Four prompts favoured LoRA and four favoured the base model. The aggregate score favoured the base model by approximately 1.34% relative to its score.

### 6.5 Qualitative observations and limitations

The outputs remained recognizable and often photorealistic, but object count, composition and relation following were not consistently correct. Some prompts produced degraded details after applying LoRA. In the Gradio smoke comparison supplied during final validation, the base output was visually better than the LoRA-strength-1 output.

CLIP cosine is an alignment proxy. It is not a comprehensive image-quality metric and does not directly measure realism, visual appeal, object count, spatial relations or diversity. The evaluation contains only eight prompts and four seeds, so the score difference should not be overstated as a universal regression.

### 6.6 Decision

The adapter is retained and made available as an optional experimental backend. Base SD 1.5 remains the default. Further LoRA training is deferred until the dataset, training setup and evaluation protocol are audited and a concrete hypothesis is identified.

**Task 5 conclusion:** LoRA training, export, inference and paired evaluation are implemented. A general improvement over the pretrained base model was not demonstrated.

---

## 7. Gradio application and end-to-end integration

### 7.1 Supported backends

The current Gradio application offers:

1. Stable Diffusion 1.5 (Recommended).
2. Stable Diffusion 1.5 + COCO LoRA (Experimental).

Stable Diffusion 2.1 is not part of the current supported model selector. The GAN models remain accessible through their own scripts and evaluation outputs rather than the live selector because their semantic quality is inadequate.

### 7.2 Application features

The application includes:

- Prompt and negative-prompt fields.
- Width and height controls.
- Inference-step and guidance-scale controls.
- Scheduler selection and scheduler description.
- Fixed or random seed selection.
- COCO LoRA adapter directory and strength controls.
- Generated image and generation-settings display.
- Aspect-ratio presets (square, portrait, landscape, wide and story) plus custom dimensions.
- Editable negative-prompt presets for general quality, photorealism, portrait/anatomy, products and architecture.
- Live token-count warnings for positive and negative prompts at the Stable Diffusion 1.5 CLIP context limit.
- Per-browser-session output folders with PNG, readable TXT metadata and structured JSON metadata.
- Recent generation history capped at thirty in-session records, with individual and latest-image download controls.
- One-click regeneration from a selected record, reusing its positive and negative prompts, dimensions, steps, guidance, scheduler, seed and backend settings.
- Complete session ZIP export containing saved images and metadata sidecars.
- Clearing the in-browser gallery does not delete the persisted session files; the history index is not automatically rebuilt after a server restart.
- Memory usage reporting.
- Explicit model initialization.
- Backend-switching lifecycle that unloads the previous pipeline before loading another.
- A re-entrant lock serializing model/generation operations.
- Bounded Gradio queue with one operation at a time.
- Local-only launch by default; public sharing is not enabled.

### 7.3 Low-VRAM behavior

The app targets the 4 GB RTX 3050. Sequential CPU offload and VAE slicing reduce GPU memory requirements but make generation slower. The application loads one full pipeline at a time and clears references/cache when switching backend.

### 7.4 Integration tests and real GPU validation

The mocked integration tests cover backend selection, caching, switching, missing adapter errors, LoRA scale forwarding, metadata and generation history. The historical target-machine Windows regression suite passed after the Matplotlib Agg backend correction and Showcase Runner integration: **349 passed in 28.07 seconds**. The latest main-branch CI after PR #28 passed **383 tests on Windows and 383 on Ubuntu**. Real GPU image generation was manually carried out through both Base SD 1.5 and COCO LoRA modes. The full Showcase Runner also loaded and generated through the configured GAN checkpoints and both diffusion backends.

The Showcase Runner's Task 6 stage constructs the Gradio Blocks interface and validates the supported backend registry and serialized queue configuration. It does not itself launch a browser session. The separate manual Gradio smoke test confirms that the application generated images through both supported backends.

**Task 6 conclusion:** The integrated Gradio application is implemented, unit-tested and manually exercised on the target GPU. A public hosted instance is a separate delivery requirement and is not claimed as completed in this report revision.

---

## 8. Software architecture and engineering decisions

### 8.1 Module separation

The repository separates the main responsibilities:

- `src/data/`: annotation loading, validation, sampling, transforms, datasets and data loaders.
- `src/text/`: text preprocessing, tokenization, CLIP encoding and alignment encoders.
- `src/models/`: generator/discriminator architectures and attention blocks.
- `src/training/`: GAN and LoRA trainers, mismatch construction, cache handling and sampler state.
- `src/inference/`: Stable Diffusion base and LoRA generation wrappers.
- `src/evaluation/`: evaluation logic.
- `scripts/`: command-line audit, smoke-test, training, generation and evaluation entry points.
- `app/`: Gradio application.
- `tests/`: unit and mocked integration tests.

### 8.2 Configuration

YAML configuration is parsed into dataclasses. Unknown keys are rejected rather than silently ignored. Paths are configurable to separate machine-specific dataset/model locations from reusable code.

The active default Stable Diffusion repository ID is standardized as `stable-diffusion-v1-5/stable-diffusion-v1-5` in the finalization patch. Historical references may remain in explicitly marked legacy material.

### 8.3 Determinism and checkpoint safety

The training tools use seeded sampling and record run configuration. GAN checkpoint signatures prevent incompatible model/training variants from being resumed accidentally. The LoRA path captures data-selection fingerprints and random-number-generator state. Exact bit-for-bit reproducibility across different CUDA/PyTorch/GPU versions is not guaranteed.

### 8.4 Testing strategy

Unit tests validate data contracts, transformations, model forward paths, losses, sampler state, configuration, generation validation, save behavior, adapter handling and UI integration contracts. Mocked tests cannot establish the visual quality of a model or guarantee that a model will fit the target GPU at every setting.

---

## 9. Test, integration and showcase acceptance status

### 9.1 Automated test suite

The latest supplied Windows PowerShell run was:

```text
python -m pytest -q
349 passed in 28.07s
```

This includes the original project tests, Task 6 integration tests and the 17 Showcase Runner tests. An earlier plotting test failure was traced to Matplotlib trying to initialize the unavailable Tk backend. The test suite now selects the non-interactive Agg backend in `tests/conftest.py`, and the subsequent complete test run passed.

### 9.2 Six-task Showcase Runner

A supplementary project-level runner was added after the six implementation work packages were complete. It does not introduce a seventh model-development task and does not train or overwrite models. It sequentially validates and demonstrates the six existing work packages, writes a timestamped report and generates a local HTML gallery.

The recorded full CUDA run was:

- Run ID: `20261217_234017_eba77922`
- Device: CUDA on NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)
- Overall status: `PASSED`
- Output directory: `outputs/project_showcase/20261217_234017_eba77922/`

| Stage | Result | Recorded duration | Evidence |
|---|---|---:|---|
| 1. COCO data audit | PASS | 19.43 s | Train/validation annotation structure checked and representative images decoded; not a full re-audit |
| 2. CLIP text processing | PASS | 13.15 s | Tokenization and frozen text encoding completed; expected embedding shape and finite values verified |
| 3. COCO GAN V2 baseline | PASS | 8.01 s | Saved EMA generator loaded and fixed-seed sample grid generated |
| 4. Attention-enhanced GAN V2 | PASS | 0.34 s | Saved attention EMA generator loaded and fixed-seed sample grid generated |
| 5. Stable Diffusion 1.5 + COCO LoRA | PASS | 54.86 s | Base and LoRA generations completed with matched settings |
| 6. Gradio integration | PASS | 0.28 s | Blocks interface constructed; backend registry and serialized queue configuration validated |

The full profile generated Base SD 1.5 and COCO LoRA images at 512x512, 15 steps, guidance 7.5, seed 42 and Euler Ancestral scheduler. GAN sample grids were generated from the configured frozen V2 baseline and attention checkpoints. The run is an integration demonstration, not a new quality benchmark.

The Showcase Runner also has a quick profile for configuration, dependency and artifact preflight checks. The earlier quick run correctly reported the GAN stages as `SKIPPED` when checkpoint paths had not yet been configured. After the exact checkpoint environment variables were set, the full run above passed all six stages.

### 9.3 Gradio runtime validation

The Gradio UI was launched locally and used to generate images through both supported backends:

1. Stable Diffusion 1.5 (Recommended).
2. Stable Diffusion 1.5 + COCO LoRA (Experimental).

The model dropdown does not offer SD 2.1. Base SD 1.5 with the PNDM reference preset remains the default. The COCO LoRA backend requires the adapter files and does not silently fall back to the base model if they are unavailable. The supplied UI comparison showed the base output visually better than the LoRA-strength-1 output. A separate scale-zero comparison produced pixel-identical supplied outputs, although the image files alone do not preserve the full generation settings; it is therefore not treated as independent proof of a particular UI control setting.

The showcase's Task 6 stage validates Gradio construction, supported backend registration and serialized queue configuration. It does not itself launch a browser or replace the separate manual UI generation check.

### 9.4 Acceptance matrix

| Acceptance area | Evidence/status |
|---|---|
| COCO annotation and image audit | Original full train/validation audit completed; representative audit demonstrated by showcase |
| CLIP text embedding contract | Smoke-tested; finite `(B, 77, 512)` token embeddings verified |
| COCO conditional GAN | Training/inference path implemented; saved EMA checkpoint loads and generates a sample grid; semantic quality limited |
| Attention GAN | Saved EMA checkpoint loads and generates a sample grid; no advantage over baseline demonstrated |
| SD 1.5 COCO LoRA | Training, export, paired evaluation and inference completed; no aggregate improvement demonstrated |
| Gradio base/LoRA integration | Both backends manually exercised; backend lifecycle and error handling covered by tests |
| Six-task showcase | Full run completed with all six stages PASS |
| Historical Windows GPU regression | 349 passed in 28.07 seconds (17 December 2026) |
| Latest main-branch cross-platform CI | 383 passed on Windows and 383 passed on Ubuntu (26 December 2026) |
| Gradio Studio application | PR #28 merged; aspect presets, negative-prompt presets, session history, downloads, regeneration and ZIP export implemented |
| Manual Gradio acceptance | User confirmed interface acceptance and successful regeneration; browser PNG/ZIP download transfer not independently completed |
| Published GitHub releases | v1.0.0, v1.1.0 and v1.2.0 published; v1.2.0 remains the latest immutable tag |

### 9.5 External submission delivery status (29 December 2026)

The public GitHub publication blocker recorded in the earlier 18 December audit has been resolved.

- The public repository is available at [Yash2822/text-to-image-generative-ai](https://github.com/Yash2822/text-to-image-generative-ai).
- The protected default branch `main` contains the completed six-task implementation, Showcase Runner, Gradio application, tests and final publication documentation. The v1.2.0 tag remains pinned to its release commit `37dc5f88e65cfc21987b9fecef6ddda18be43596`; later code, dependency, test and documentation maintenance commits do not move the release tag.
- All three GitHub Releases are published: [v1.0.0](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.0.0), [v1.1.0](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.1.0) and [v1.2.0](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.2.0). All three tags retain their recorded release targets; v1.2.0 is not intended to move with subsequent main-branch maintenance commits.
- PR #11 is merged. It adds bounded dependency ranges, LoRA-stack validation in CI, safer Showcase Runner exit-code semantics, missing-VAE regression tests, full key-package environment capture and accurate learning-rate logging in LoRA training metrics.
- PR #12 is merged and synchronizes the final public README, repository audit and engineering-report delivery addendum.
- PR #19 added the Stable Diffusion 1.5 / PNDM reference inference preset. PRs #26 and #27 added prompt-token and reference-workflow tests. PR #28 upgraded the Gradio Studio with session-based image history, aspect-ratio and negative-prompt presets, downloads, exact regeneration and ZIP export. All are merged.
- GitHub Actions run [51975700338](https://github.com/Yash2822/text-to-image-generative-ai/actions/runs/51975700338), run on the latest protected `main`, passed 383 tests on Windows and 383 on Ubuntu. Each platform reports one upstream FastAPI/OpenTelemetry deprecation warning.
- The latest published release remains v1.2.0, pinned to its immutable 20 December tag target. The subsequent merged application work is on main and has not yet been tagged as a new release.
- Five Dependabot PRs (#20-#24) are currently open for Gradio, PyYAML, PEFT, Matplotlib and Pillow. No workflow runs were found for their head commits during the 29 December review; these updates remain optional maintenance and are not part of the internship acceptance baseline.
- The author reports that the updated UI's manual acceptance checklist and regeneration were completed. Session ZIP creation was observed, but the browser download of the ZIP and an individual PNG was not independently completed.

The Gradio application was manually exercised through both supported backends on 20 December 2026. A temporary public share URL, `https://dfe798ad34dbd55cae.gradio.live`, was confirmed working by the project author on that date. This is a temporary Gradio tunnel, not permanent hosting. Gradio described it as best-effort for up to one week, and it requires the local application and machine to remain active. The URL must be rechecked or regenerated before an evaluator relies on it.

The matched manual Base SD 1.5 and COCO LoRA demonstration used 512 x 512 resolution, 20 steps, guidance 6.0, Euler Ancestral scheduler and seed 69. The Base run recorded 34.25 seconds; the COCO LoRA run recorded 49.74 seconds at LoRA strength 1.0. These are single demonstration timings, not a formal speed benchmark. The recorded paired evaluation findings remain unchanged: the COCO LoRA did not demonstrate aggregate improvement over Base SD 1.5.

The original full Showcase Runner execution remains recorded as run `20261217_234017_eba77922`, with all six stages marked PASS. The project output directory is `outputs/project_showcase/20261217_234017_eba77922/`. The final evidence package contains a compiled run record based on the saved console transcript and this report; the original generated `summary.md`, `summary.json`, `environment.json` and runner-generated `gallery/index.html` were not available in the package assembly session. They should be copied from the project machine if the portal specifically requests the original run artifacts.

The Showcase Runner's exit code is now tied to the selected-stage result: a selected `SKIPPED`, `PARTIAL` or `FAIL` stage produces a non-zero exit code. Tasks deliberately excluded with `--only` remain visible as skipped in the report without failing the selected subset.

The remaining external requirement is to compare the exact six-task `View Track Details` rubric and pre-submission confirmations in the internship portal. Those portal-specific instructions have not been supplied for criterion-by-criterion verification. The portal's requirements remain authoritative for the final one-time submission.

1. **GAN visual quality:** The GAN results are not semantically competitive with pretrained diffusion generation.
2. **Attention comparison size:** The attention comparison uses eight prompts. It demonstrates no improvement in that experiment, not a universal conclusion about self-attention.
3. **LoRA evaluation size:** Eight prompts and four seeds provide a small sample. CLIP similarity is not a complete perceptual benchmark.
4. **Training resolution:** LoRA training at 256×256 trades detail for VRAM feasibility and may constrain fine-grained learning.
5. **COCO subset:** The LoRA run uses 5,000 caption-image rows, not the full COCO dataset.
6. **Hardware:** The 4 GB VRAM target drives small batch sizes, sequential CPU offload and reduced throughput.
7. **Environment reproducibility:** The project now uses bounded compatibility ranges for its Python dependencies and validates the resolved dependency graph on Ubuntu and Windows. PyTorch remains installed separately by hardware/CUDA profile. Exact reruns still require recording `pip freeze`, the resolved Hugging Face model revision and the CUDA/GPU environment.
8. **Model revision:** A null Hugging Face model revision can resolve to a newer repository revision in future runs. Record a resolved commit hash for exact future reproduction.
9. **GPU coverage:** Unit tests largely use CPU or mocked pipelines. They do not replace real CUDA smoke tests.

---

## 11. Conclusion

The project delivered a modular text-to-image experimentation system spanning COCO data auditing, CLIP text processing, conditional GANs, spatial self-attention, Stable Diffusion LoRA adaptation and a Gradio inference interface.

The most important result is not that every model improved. It is that the project developed a repeatable workflow for implementing, testing and evaluating alternative approaches under a constrained hardware budget. The experiments show that adding an architectural component or fine-tuning a pretrained model does not automatically improve generation quality. In the recorded evaluations, the GAN attention variant did not outperform the GAN baseline, and the COCO LoRA did not outperform base SD 1.5 on aggregate CLIP similarity.

The application therefore uses base SD 1.5 as the recommended backend and retains the COCO LoRA as an experimental option. The GAN variants remain documented research artifacts rather than end-user generation choices.

The six implementation work packages have been completed, and the supplementary Showcase Runner executed all six stages successfully using the saved model artifacts. The latest main-branch CI run passed with 383 tests on Windows and 383 on Ubuntu. PR #28 upgraded the Gradio Studio and is merged on protected `main`. The final application uses base SD 1.5 with the verified PNDM reference configuration; the COCO LoRA remains an experimental comparison backend. The user completed the manual UI acceptance checklist and confirmed exact regeneration works. The session ZIP file was created, but the browser download transfer of the ZIP and an individual PNG remains unverified. The remaining work is limited to the final file-download check and internship-portal submission, not further model development.

---

## 12. Supplementary project demonstration and future work

### 12.1 Six-task Showcase Runner (completed supplementary utility)

The Showcase Runner is a completed supplementary demonstration and validation utility, not a seventh assigned model-development task. It operates on the six existing work packages, validates artifact availability, performs fixed-seed inference, serializes GPU work, records task-level PASS/FAIL/SKIPPED outcomes and produces a timestamped report and gallery. It never starts training automatically.

The runner is published in GitHub release [`v1.1.0`](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.1.0). The original six-task implementation is preserved in [`v1.0.0`](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.0.0). The latest application/documentation update is published in [`v1.2.0`](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.2.0).

### 12.2 Work intentionally outside the internship submission scope

Potential post-submission improvements include rehydrating the Gradio history index from persisted session folders after a server restart, a controlled Model Comparison Lab, permanent hosted inference and a separately evaluated LoRA V2 experiment. These are not required for the six assigned work packages and are intentionally deferred until after the one-time internship submission. The Showcase Runner is retained because it validates and demonstrates the existing six tasks within the same training project. Any later feature work should remain on separate branches so the submitted baseline remains reproducible.

## Appendix A. Key commands

```powershell
# COCO validation audit
python scripts/audit_coco_dataset.py

# CLIP smoke test
python scripts/smoke_test_coco_text_encoder.py --split both --device auto

# GAN V2 baseline / attention training (examples only; do not retrain frozen runs)
python scripts/train_coco_text_gan_v2.py --architecture baseline --run-name v2-baseline --max-steps 10000 --batch-size 2 --base-channels 16 --seed 42 --device auto
python scripts/train_coco_text_gan_v2.py --architecture attention --run-name v2-attention --max-steps 10000 --batch-size 2 --base-channels 16 --seed 42 --device auto

# LoRA training
python scripts/train_sd15_coco_lora.py --config configs/sd15_coco_lora.yaml

# Gradio UI
$env:SD15_COCO_LORA_ADAPTER_DIR = "$HOME\sd_lora_runs\sd15_coco_lora\adapter"
python -m app.gradio_app

# Optional temporary public Gradio link (not permanent hosting)
python -m app.gradio_app --share

# Six-task showcase
python -m app.project_showcase --profile quick
python -m app.project_showcase --profile full --device cuda

# Test suite
python -m pytest -q
```

## Appendix B. Recorded evaluation numbers

| Comparison | Baseline | Experimental variant | Difference |
|---|---:|---:|---:|
| COCO Text-GAN V2 mean CLIP cosine | 0.2247500 | Attention: 0.2016375 | −0.0231125 |
| SD 1.5 mean CLIP cosine | 0.3142789351 | COCO LoRA: 0.3100747857 | −0.0042041494 |

These scores are reported as recorded by the experiments. They should not be directly compared across different model families or interpreted as perceptual quality scores.


## References

1. Lin, T.-Y. et al. (2014). *Microsoft COCO: Common Objects in Context*. ECCV. https://arxiv.org/abs/1405.0312
2. COCO Consortium. *COCO Terms of Use*. Dataset annotations and website are licensed under CC BY 4.0; image copyright remains with the respective image owners and use must follow the applicable Flickr terms. https://cocodataset.org/dataset/termsofuse.htm
3. Radford, A. et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML. https://arxiv.org/abs/2103.00020
4. Goodfellow, I. et al. (2014). *Generative Adversarial Nets*. NeurIPS. https://arxiv.org/abs/1406.2661
5. Zhang, H. et al. (2019). *Self-Attention Generative Adversarial Networks*. ICML. https://arxiv.org/abs/1805.08318
6. Rombach, R. et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR. https://arxiv.org/abs/2112.10752
7. Hu, E. J. et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR. https://arxiv.org/abs/2106.09685
8. Stable Diffusion v1.5 model card. The selected Diffusers-compatible repository identifies its license as CreativeML OpenRAIL-M. Review the model card and license before redistribution. https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
9. Hugging Face Diffusers documentation. https://huggingface.co/docs/diffusers
10. Gradio documentation. https://www.gradio.app/docs

## Third-party data and model use

The project repository contains source code and configuration, not COCO images or pretrained Stable Diffusion weights. COCO annotations and website content are CC BY 4.0; COCO image files are owned by their respective copyright holders and are subject to the source image terms. Stable Diffusion 1.5 is distributed under the CreativeML OpenRAIL-M license. The project does not repackage the base model weights. Any redistribution of the trained LoRA adapter or generated images should be reviewed against the applicable model and source-image terms.
