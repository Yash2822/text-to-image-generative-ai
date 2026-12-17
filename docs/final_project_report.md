# Final Engineering Project Report
## COCO-Based Text-to-Image Generation Using Conditional GANs, CLIP and Stable Diffusion

**Project status:** Finalization draft based on the repository audit bundle uploaded on 17 December 2026

**Target release:** Version 1.0

**Primary environment:** Windows, Python 3.10, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)

**Dataset:** MS COCO 2017

**Report status:** Technical content assembled; automated regression suite passed on 17 December 2026; final Git review, runtime acceptance record and release commit remain pending

---

## Abstract

This project develops a modular text-to-image experimentation and inference system using the MS COCO 2017 image-caption dataset. The work is organized into six implementation packages: (1) COCO dataset auditing and data validation, (2) caption preprocessing and CLIP text encoding, (3) a COCO-specific conditional generative adversarial network (GAN), (4) a spatial self-attention GAN variant, (5) parameter-efficient Stable Diffusion 1.5 adaptation through LoRA, and (6) a Gradio application that exposes the pretrained base diffusion model and the experimental COCO LoRA adapter.

The project emphasizes software engineering under constrained hardware, including modular model/data boundaries, deterministic sampling, checkpoint validation and resumption, low-memory model loading, unit tests, metadata capture and paired evaluation. The principal research finding is that successful implementation does not guarantee improved generative quality. The COCO GAN variants did not reach adequate semantic image quality, spatial self-attention did not outperform the matched GAN baseline in the recorded evaluation, and the trained COCO LoRA did not demonstrate an aggregate improvement over the pretrained Stable Diffusion 1.5 model. Consequently, the application retains base SD 1.5 as its recommended backend and presents COCO LoRA as experimental.

The first repository audit run exposed a Windows environment issue: Matplotlib attempted to initialize the Tk backend and could not load Tcl/Tk resources. A test-only Agg backend configuration was added. After applying that correction and adding a configuration regression test, the user reran the complete suite on the target Windows environment on 17 December 2026: `pytest -q` reported **332 passed in 39.55 seconds**. This clears the automated regression gate for the tested repository state; it does not replace the remaining release, Git and manual runtime checks.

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
- Generated image and metadata display.
- Optional image saving.
- Session-specific generation history capped at ten items.
- Memory usage reporting.
- Explicit model initialization.
- Backend-switching lifecycle that unloads the previous pipeline before loading another.
- A re-entrant lock serializing model/generation operations.
- Bounded Gradio queue with one operation at a time.
- Local-only launch by default; public sharing is not enabled.

### 7.3 Low-VRAM behavior

The app targets the 4 GB RTX 3050. Sequential CPU offload and VAE slicing reduce GPU memory requirements but make generation slower. The application loads one full pipeline at a time and clears references/cache when switching backend.

### 7.4 Integration tests and real GPU validation

The mocked integration tests cover backend selection, caching, switching, missing adapter errors, LoRA scale forwarding, metadata and generation history. Real GPU smoke generation was manually carried out with the base and COCO LoRA backends. Final release acceptance still requires the target-machine test suite to pass after the Matplotlib backend correction and a recorded check of backend switching, save path and metadata.

**Task 6 conclusion:** The integrated Gradio application is implemented. The remaining release task is to finish the reproducibility and acceptance record, not to introduce another generation model.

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

## 9. Test and acceptance status

### 9.1 Final automated test run

The original audit snapshot reported 330 passed and one failure out of 331 collected tests. The failure was caused by Matplotlib selecting the Tk backend and the local Python installation being unable to load Tcl/Tk resources. It occurred before the visualizer assertions ran.

A test-only `tests/conftest.py` now selects the non-interactive Agg backend before tests import `matplotlib.pyplot`. One additional configuration regression test verifies that the baseline SD configuration uses the same current Stable Diffusion 1.5 model ID as the application and LoRA workflow.

The user reran the complete suite on the target Windows virtual environment on **17 December 2026**:

```text
pytest -q
332 passed in 39.55s
```

This is the recorded passing result for the repository state tested at that time. It is not a guarantee for subsequent untested modifications.

### 9.2 Acceptance matrix

| Acceptance area | Evidence/status |
|---|---|
| COCO annotation and image audit | Completed on the target dataset; results documented |
| CLIP text embedding contract | Smoke-tested; expected `(B, 77, 512)` output contract |
| COCO GAN training/inference path | Implemented and exercised; semantic image quality remains limited |
| Attention variant | Implemented and evaluated; no demonstrated gain over baseline |
| LoRA training and inference | Completed; paired evaluation recorded |
| Gradio base and LoRA generation | Manually exercised on target GPU |
| LoRA scale-zero comparison | Supplied comparison images were visually/pixel identical in the reviewed pair; preserve the generated metadata when archiving the evidence |
| SD 2.1 removed from active selector | Confirmed in current app source and regression test |
| Full automated test suite | **PASS: 332 passed in 39.55 seconds on 17 December 2026** |
| Backend switching and saved metadata | Confirm final run's backend-switching, save-path and metadata evidence before tagging the release |
| Final README/report and clean Git release | Documentation prepared; final Git review and commits pending |

### 9.3 Remaining release actions

1. Inspect current `git status`, staged/unstaged diffs and recent commits after applying the finalization patch.
2. Review the omitted `SD15_COCO_LORA_README.md`, `TASK6_LORA_INTEGRATION_README.md` and `data/README.md` so no contradictory instructions remain.
3. Review tracked and untracked backup files before deciding whether to retain or remove them from version control. `.gitignore` does not untrack existing files.
4. Confirm backend switching, generated-image save paths and metadata on the target app build.
5. Commit the verified Task 6 integration and release documentation, then tag Version 1.0 only when the working tree is clean.

---

## 10. Limitations and threats to validity

1. **GAN visual quality:** The GAN results are not semantically competitive with pretrained diffusion generation.
2. **Attention comparison size:** The attention comparison uses eight prompts. It demonstrates no improvement in that experiment, not a universal conclusion about self-attention.
3. **LoRA evaluation size:** Eight prompts and four seeds provide a small sample. CLIP similarity is not a complete perceptual benchmark.
4. **Training resolution:** LoRA training at 256×256 trades detail for VRAM feasibility and may constrain fine-grained learning.
5. **COCO subset:** The LoRA run uses 5,000 caption-image rows, not the full COCO dataset.
6. **Hardware:** The 4 GB VRAM target drives small batch sizes, sequential CPU offload and reduced throughput.
7. **Environment reproducibility:** Requirements use minimum version ranges and PyTorch is installed separately by hardware/CUDA profile. A frozen environment manifest is still recommended.
8. **Model revision:** A null Hugging Face model revision can resolve to a newer repository revision in future runs. Record a resolved commit hash for exact future reproduction.
9. **GPU coverage:** Unit tests largely use CPU or mocked pipelines. They do not replace real CUDA smoke tests.

---

## 11. Conclusion

The project delivered a modular text-to-image experimentation system spanning COCO data auditing, CLIP text processing, conditional GANs, spatial self-attention, Stable Diffusion LoRA adaptation and a Gradio inference interface.

The most important result is not that every model improved. It is that the project developed a repeatable workflow for implementing, testing and evaluating alternative approaches under a constrained hardware budget. The experiments show that adding an architectural component or fine-tuning a pretrained model does not automatically improve generation quality. In the recorded evaluations, the GAN attention variant did not outperform the GAN baseline, and the COCO LoRA did not outperform base SD 1.5 on aggregate CLIP similarity.

The application therefore uses base SD 1.5 as the recommended backend and retains the COCO LoRA as an experimental option. The GAN variants remain documented research artifacts rather than end-user generation choices.

The automated regression gate is now green on the target Windows environment (332 passed). The Version 1.0 release should be declared only after the remaining runtime acceptance checks are recorded, omitted instructions and tracked backups are reviewed, and all intended code/documentation changes are committed with a clean working tree.

---

## 12. Future work

The following work is intentionally separated from the Version 1.0 deliverable.

### 12.1 Six-task Showcase Runner

Build a single command-line runner that sequentially validates the six work packages using existing datasets, checkpoints and adapter files. It should:

- Validate artifact availability before execution.
- Run the COCO audit or a clearly labelled quick metadata check.
- Verify CLIP tokenization and embedding shape/finiteness.
- Generate fixed-seed samples from the saved COCO GAN baseline and attention checkpoints.
- Generate matched base SD 1.5 and COCO LoRA samples.
- Verify that the Gradio interface constructs with only the supported backends.
- Release each model before loading the next one to avoid GPU-memory accumulation.
- Produce `summary.json`, `summary.md`, environment metadata and a gallery.
- Report each stage as `PASS`, `FAIL` or `SKIPPED`; missing checkpoints must never be reported as passed.
- Never start training automatically.

### 12.2 Model Comparison Lab

Extend the Gradio application with repeatable fixed-seed backend comparisons, prompt history, side-by-side image review, LoRA strength sweeps, human preference scoring and CSV/JSON export.

### 12.3 Controlled LoRA V2

Do not increase rank or training steps blindly. First inspect caption quality, image selection, crops, learning-rate behavior and adapter behavior. Define a held-out prompt set and frozen base model, state one hypothesis, change one training variable at a time, and compare the new adapter against the frozen Version 1 adapter and base model.

### 12.4 UI and usability

Improve the visual hierarchy, add clear loading states, separate normal generation from experiment comparison, and make saved metadata/results easier to browse. UI polish should build on the existing lifecycle and backend abstractions rather than replace them.

---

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

# Test suite
python -m pytest tests/ -q
```

## Appendix B. Recorded evaluation numbers

| Comparison | Baseline | Experimental variant | Difference |
|---|---:|---:|---:|
| COCO Text-GAN V2 mean CLIP cosine | 0.2247500 | Attention: 0.2016375 | −0.0231125 |
| SD 1.5 mean CLIP cosine | 0.3142789351 | COCO LoRA: 0.3100747857 | −0.0042041494 |

These scores are reported as recorded by the experiment. They should not be directly compared across different model families or interpreted as perceptual quality scores.
