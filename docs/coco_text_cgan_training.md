# COCO Text-CGAN controlled training experiment

This update adds a bounded training harness for the Task 3 baseline and Task 4
self-attention variant. It does not alter either generator/discriminator
implementation or the existing one-step trainer.

## Why the first run is step-limited

The COCO training split contains 591,753 image-caption pairs. A full pass is
not a sensible first training job on a 4 GB laptop GPU, particularly while
frozen CLIP features are computed online for every batch. The default run is
therefore capped at 100 optimizer steps. This is an integration/optimization
pilot, not a claim that the model should produce high-quality images after 100
steps.

The script uses the existing COCO image-caption DataLoader, CLIP tokenizer and
frozen text encoder, and `COCOTextCGANTrainer`. CLIP outputs are computed online
rather than cached so the first experiment stays simple and easy to audit.

## Additive files and one backward-compatible loader extension

- `src/data/resumable_random_sampler.py`: deterministic random sampler with
  exact mid-epoch state save/resume.
- `src/data/coco_dataloader.py`: adds optional `sampler_factory`; existing
  callers retain the old behavior when it is omitted.
- `scripts/train_coco_text_cgan.py`: bounded train/sample/checkpoint runner.
- `tests/`: sampler, loader integration, training utility, checkpoint,
  initialization-matching, and existing COCO text-CGAN tests.

Exact data-order resumption requires `num_workers=0`. The script explicitly
sets that value, which is also the project's current Windows-safe setting.

## First controlled comparison

Run these with the same config, seed, batch size, base width and step budget:

```powershell
python scripts/train_coco_text_cgan.py --architecture baseline --run-name coco_baseline_seed42 --max-steps 100 --batch-size 1 --base-channels 16 --seed 42 --device auto

python scripts/train_coco_text_cgan.py --architecture attention --run-name coco_attention_seed42 --max-steps 100 --batch-size 1 --base-channels 16 --seed 42 --device auto
```

The baseline and attention variants receive matching initial weights for all
shared generator and discriminator layers. The random latent-noise stream,
COCO sample order, validation prompts, and fixed sample noise are also matched
by seed. The attention layers themselves are extra parameters; their residual
scale is initialized to zero, so attention starts as an identity operation.

## Output

Each run writes outside the Git repository by default, under `%USERPROFILE%\coco_text_cgan_runs\<run-name>\` on Windows. Use `--output-root` to choose another location.

- `run_config.json`: model and optimizer settings, excluding local dataset paths.
- `fixed_validation_prompts.json`: exact validation image IDs, caption IDs and
  caption strings used for sample comparisons.
- `metrics.csv`: per-step generator/discriminator losses and discriminator
  probabilities.
- `samples/step_00000000.png`, and interval/final PNGs: fixed validation
  prompts with real and generated images side by side.
- `checkpoint_latest.pt`: model weights, both optimizer states, global step,
  sampler position and CPU/CUDA random-number-generator states.

The checkpoint is written atomically. The script also writes an initial
step-zero checkpoint and saves the most recent completed step on Ctrl+C. If
Ctrl+C lands during an optimizer update, it preserves the previous durable
checkpoint instead of saving partially updated weights.

## Resume

`--max-steps` is the target total step count, not additional steps. To extend a
100-step attention run to 200 steps:

```powershell
python scripts/train_coco_text_cgan.py --architecture attention --run-name coco_attention_seed42 --max-steps 200 --batch-size 1 --base-channels 16 --seed 42 --device auto --resume
```

Keep the architecture, seed, batch size, base channels, model config, CLIP
model, and sample count unchanged. The script validates the checkpoint
signature, COCO pair count, and fixed validation prompts before resuming.

## What this pilot can and cannot show

The outputs let us check whether losses remain finite, whether optimization
runs without instability, and whether generated samples begin changing in a
consistent way. A 100-step run is too small to establish useful image quality
or a Task 4 improvement. We should inspect baseline and attention samples at
identical steps before selecting a longer budget.

No FID, CLIPScore, convergence, or image-quality improvement is claimed by
this training harness. A later evaluation step must use a fixed validation
prompt set and a suitable metric protocol.

## Commands to validate the update

```powershell
pytest tests/test_resumable_random_sampler.py tests/test_coco_dataloader_sampler.py tests/test_coco_text_cgan_experiment.py tests/test_coco_text_cgan.py tests/test_coco_text_cgan_attention.py -q

python scripts/train_coco_text_cgan.py --help
```

No full COCO training is started by tests or by importing the script.
