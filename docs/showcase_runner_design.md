# Six-Task Showcase Runner: Design Specification

## Purpose

Provide one reproducible command that demonstrates the six project work packages using existing datasets, checkpoints, model caches and adapter files. It must not silently train models, download large datasets, or label missing artifacts as successful.

The showcase is both a presentation tool and an integration check. It does not replace unit tests, full dataset audits or the standalone evaluation scripts.

## Command interface

Proposed interface:

```powershell
# Fast code/config/artifact validation. No full model generation.
python -m app.project_showcase --profile quick

# Sequential, real-artifact demonstration.
python -m app.project_showcase --profile full --device cuda

# Full demo and launch the UI after all checks.
python -m app.project_showcase --profile full --device cuda --launch-ui
```

The entry point is a proposed post-Version-1 feature. It is not present in the audited repository yet.

## Six stages

| Stage | Task | Quick profile | Full profile |
|---|---|---|---|
| 1 | COCO audit/data | Verify config paths and annotation file structure; report availability | Run configured full audit or a documented representative audit |
| 2 | CLIP text processing | Validate tokenizer config and expected embedding contract | Load tokenizer/encoder, encode fixed captions, verify shape and finite values |
| 3 | Conditional GAN | Verify model class, config and checkpoint path | Load saved baseline checkpoint, generate fixed-seed sample grid |
| 4 | Attention GAN | Verify attention model/checkpoint path | Load saved attention checkpoint, generate matched fixed-seed samples |
| 5 | Diffusion/LoRA | Verify base model ID and adapter files | Generate base and LoRA images with identical prompt/seed/settings |
| 6 | Gradio application | Build Blocks, assert supported backends and queue constraints | Build app, check backend registrations and optionally launch UI |

## Artifact configuration

A dedicated `configs/showcase.yaml` should contain only paths and execution controls, not model weights. Example:

```yaml
showcase:
  output_root: outputs/project_showcase
  seed: 42
  prompt: "a brown dog running through a grassy field"
  width: 512
  height: 512
  steps: 20
  guidance_scale: 7.5
  device: auto

artifacts:
  coco_config: configs/coco_caption.yaml
  gan_baseline_checkpoint: null
  gan_attention_checkpoint: null
  lora_adapter_dir: "%USERPROFILE%/sd_lora_runs/sd15_coco_lora/adapter"
```

Checkpoint paths must be configured explicitly. The runner must not guess which of several old pilot checkpoints is the final run.

## Execution and GPU lifecycle

The full profile should run model stages sequentially:

1. Load one model.
2. Run inference.
3. Save image(s) and metadata.
4. Delete model references and clear CUDA cache.
5. Continue to the next model.

Do not keep both GAN checkpoints and diffusion pipelines resident on a 4 GB GPU. The runner should fail fast on an out-of-memory error and retain already completed stage results.

## Result status

Every stage must produce one status:

- `PASS`: the stage's defined validation completed.
- `FAIL`: an expected operation ran and failed.
- `SKIPPED`: a prerequisite artifact/path was unavailable or the profile intentionally omitted the expensive operation.

A missing checkpoint must produce `SKIPPED`, not `PASS`. A low-quality generated image may still be a `PASS` for an inference/plumbing check, but the report must separately record qualitative limitations. A full audit and a limited audit must be distinguished explicitly.

## Outputs

Each run should create an immutable timestamped directory:

```text
outputs/project_showcase/<run_id>/
    summary.json
    summary.md
    environment.json
    dataset/
        audit_summary.json
    clip/
        embedding_check.json
    gan_baseline/
        samples.png
        metadata.json
    gan_attention/
        samples.png
        metadata.json
    diffusion_base/
        image.png
        metadata.json
    diffusion_lora/
        image.png
        metadata.json
    gallery/
        index.html
```

The summary should record the code revision, execution profile, device, model IDs/revisions, resolved artifact paths, seeds, generation settings, start/end timestamps and stage statuses. Do not include API tokens or other secrets.

## Reliability requirements

- No training job is started implicitly.
- No model revision is silently changed during a run; record the resolved revision when available.
- Use explicit checkpoint paths and validate checkpoint format/signature.
- Keep data/model outputs outside Git through `.gitignore`.
- Do not overwrite prior showcase run directories.
- Handle Ctrl+C by preserving completed stage outputs and recording interruption.
- Use `try/finally` to release model objects and CUDA memory.
- Do not infer model quality from successful image generation.
- Include an option to run only selected stages for debugging.

## Acceptance criteria

1. `--profile quick` runs without loading diffusion weights or GAN checkpoints.
2. `--profile full` executes the available stages and marks missing assets as skipped.
3. GAN baseline and attention samples use identical prompt, seed and generation settings where their APIs permit.
4. Base SD and LoRA images use identical prompt, seed, dimensions, scheduler, steps and guidance.
5. Only one heavyweight model pipeline is loaded at a time.
6. Every output includes metadata and a consolidated summary.
7. The same configured paths and seed reproduce the same control flow, though exact pixels may vary across hardware/software stacks.
8. The runner is covered by unit tests with mocked model loaders and filesystem artifacts.
