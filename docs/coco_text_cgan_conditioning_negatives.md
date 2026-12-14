# COCO Text-CGAN: explicit caption-mismatch negatives

## Why this update exists

The GroupNorm pilot completed its 200-step runs, but the generated samples remained texture/noise-like and looked very similar across the fixed prompts. The pilot is far too small to judge final image quality, but the current discriminator objective had a specific weakness: it saw matched real image-caption pairs as positive and generated image-caption pairs as negative, but it never saw a real image paired with an unrelated caption.

A projection discriminator can therefore obtain a useful realism signal while learning to rely too little on caption compatibility. This update adds explicit mismatched real-image/caption negatives.

## New discriminator objective

For each training batch:

1. `(real image, matching caption)` is a positive pair.
2. `(generated image, matching caption)` is a negative pair.
3. `(real image, caption from a different COCO image)` is a negative pair.

The discriminator loss is the mean of these three BCE-with-logits terms. The generator is still trained to make `(generated image, matching caption)` score as real.

The wrong-caption assignment is deterministic and checks `image_ids`. It will not use another caption belonging to the same COCO image as a negative. If a valid assignment cannot be constructed, the batch is rejected rather than silently creating a false negative.

## Batch size and DataLoader

The experiment script now requires `--batch-size >= 2` and uses `drop_last=True` for the training loader. The COCO training split has an odd number of caption pairs, so this drops only the final incomplete batch when using batch size 2. Validation remains unchanged.

The 4 GB RTX 3050 pilot previously used about 337 MiB of allocated CUDA memory at batch size 1. Batch size 2 should remain conservative, but actual peak memory must be checked on the user's machine because the mismatched discriminator pass retains additional activations for backward.

## Fixed-prompt evaluation correction

Previously, each fixed caption had a different latent noise vector. This made visual comparisons between prompts less controlled. The updated script repeats one fixed latent vector across all fixed validation captions. During this comparison, the caption is the only intended input difference.

## Metrics added

`metrics.csv` now includes:

- `discriminator_mismatch_loss`
- `discriminator_mismatch_probability`

A low mismatch probability indicates that the discriminator is learning to reject real images paired with captions from other images. It is an alignment diagnostic, not a standalone image-quality metric.

Console output continues to show rolling means over `--log-every` steps. CSV rows retain per-optimizer-step metrics.

## Checkpoints

Checkpoint format is now version 3. The new objective and batch configuration are part of the model signature. GroupNorm pilot checkpoints from format version 2 must not be resumed with this code. Start fresh run names for both baseline and attention.

## Recommended pilot commands

Run the same settings for both models:

```powershell
python scripts/train_coco_text_cgan.py --architecture baseline --run-name coco_baseline_mismatch_seed42 --max-steps 1000 --batch-size 2 --base-channels 16 --seed 42 --device auto

python scripts/train_coco_text_cgan.py --architecture attention --run-name coco_attention_mismatch_seed42 --max-steps 1000 --batch-size 2 --base-channels 16 --seed 42 --device auto
```

The two models share initialization for their common layers, use the same sampler seed, and use the same fixed validation captions and repeated latent vector. The first run is a controlled pilot, not a full COCO epoch and not a promise of photorealistic outputs.

## Validation

Run focused tests:

```powershell
pytest tests/test_caption_mismatch.py tests/test_coco_text_cgan.py tests/test_coco_text_cgan_attention.py tests/test_coco_text_cgan_experiment.py tests/test_coco_text_cgan_normalization.py tests/test_resumable_random_sampler.py -q
```

Expected local test result for this package: 47 passed.

Then run both experiments and inspect:

- `discriminator_mismatch_loss` and `discriminator_mismatch_probability`;
- generated images at the fixed prompts;
- whether outputs differ when only the caption changes;
- peak allocated CUDA memory.

Do not infer success from adversarial losses alone.
