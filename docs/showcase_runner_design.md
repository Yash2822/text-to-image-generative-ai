# Six-Task Showcase Runner: Implementation Notes

**Status:** Implemented as `app/project_showcase.py` on the post-`v1.0.0` feature branch.

## Architecture

The runner is an orchestration layer over existing data, model, inference and Gradio APIs. It does not duplicate model logic and never starts training jobs.

```text
CLI / configs/showcase.yaml
          |
          v
  Stage orchestrator
          |
          +--> Task 1: COCO metadata + sampled/full image integrity checks
          +--> Task 2: CLIP tokenizer + frozen token-level text encoder
          +--> Task 3: COCO Text-GAN V2 baseline EMA checkpoint inference
          +--> Task 4: COCO Text-GAN V2 attention EMA checkpoint inference
          +--> Task 5: Base SD 1.5 then COCO LoRA, with matched settings
          +--> Task 6: Gradio Blocks construction and backend/queue validation
          |
          v
   Immutable run directory
          +--> summary.json
          +--> summary.md
          +--> environment.json
          +--> stage metadata and generated images
          +--> gallery/index.html
```

## Important design decisions

1. **Profiles:** `quick` checks paths, imports, checkpoint/adapter presence and Gradio construction without loading model weights. `full` runs actual data/model inference.
2. **No checkpoint guessing:** exact GAN V2 baseline and attention checkpoint paths are supplied in `configs/showcase.yaml`, CLI arguments or environment variables. An absent checkpoint is `SKIPPED`; an invalid or mismatched checkpoint is `FAIL`.
3. **Correct checkpoint weights:** Tasks 3 and 4 load `ema_generator_state_dict`, validate the checkpoint format and architecture label, and do not restore optimizer/training state.
4. **Controlled GAN comparison:** baseline and attention use the same prompt list, latent seed and number of samples per prompt.
5. **Matched diffusion comparison:** base and LoRA use the same prompt, negative prompt, seed, dimensions, steps, guidance and scheduler. The base pipeline is released before the LoRA pipeline is initialized.
6. **Sequential GPU use:** CLIP, each GAN generator, and the diffusion backends are released before the next heavyweight stage. CUDA cache cleanup is attempted between stages.
7. **Truthful status:** `PASS`, `FAIL`, `SKIPPED`, `PARTIAL` and `INTERRUPTED` are distinct. An inference `PASS` is not an image-quality claim.
8. **Non-destructive results:** every execution receives a unique timestamped output directory; existing results are never overwritten.
9. **No secrets:** the environment report records package/runtime versions, device, Git commit and branch, but does not dump environment variables or tokens.

## Acceptance checks covered by code and unit tests

- Configuration parsing and Windows environment-variable expansion.
- Unique output directory creation.
- Stage filtering and status aggregation.
- Markdown/JSON summary and HTML gallery generation.
- Multiple samples per prompt in generated GAN grids.
- Orchestration of direct stage results and composite `(result, auxiliary)` returns for Task 5/6.

## Runtime acceptance still required on the target Windows machine

The unit tests use local, lightweight helpers and mocks. The full profile must still be run on the user's Windows environment to verify actual COCO paths, external GAN checkpoint paths, Hugging Face model access, adapter loading, RTX 3050 memory behavior and Gradio construction. The runner records missing external assets as skipped rather than claiming all six runtime demonstrations passed.
