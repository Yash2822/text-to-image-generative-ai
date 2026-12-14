# COCO Text-CGAN conditioning correction

This is an additive patch for the existing COCO text-conditioned GAN project. It preserves the legacy 64x64 shape CGAN and the COCO baseline/attention model architectures.

## Changes

- Adds explicit mismatched real-image/caption negative pairs to the discriminator objective.
- Adds a deterministic, image-ID-aware caption mismatch index builder.
- Records mismatch loss and mismatch probability in `metrics.csv`.
- Requires training batches of at least two and drops an incomplete final batch.
- Repeats one fixed latent vector across fixed validation prompts for a controlled prompt-sensitivity check.
- Increments checkpoint format to version 3 so the old GroupNorm pilot checkpoints cannot be resumed accidentally.

## Files to merge

Extract this ZIP into the project root and overwrite matching files:

- `scripts/train_coco_text_cgan.py`
- `src/training/coco_text_cgan_trainer.py`
- `src/training/caption_mismatch.py` (new)
- `tests/test_coco_text_cgan.py`
- `tests/test_coco_text_cgan_attention.py`
- `tests/test_coco_text_cgan_experiment.py`
- `tests/test_caption_mismatch.py` (new)
- `docs/coco_text_cgan_conditioning_negatives.md` (new)

No dataset, checkpoint, model architecture source or legacy CGAN file is overwritten.

## Tests

```powershell
pytest tests/test_caption_mismatch.py tests/test_coco_text_cgan.py tests/test_coco_text_cgan_attention.py tests/test_coco_text_cgan_experiment.py tests/test_coco_text_cgan_normalization.py tests/test_resumable_random_sampler.py -q
```

Expected: 47 passed.

## Start fresh pilot runs

Old GroupNorm pilot checkpoints use checkpoint format version 2. This update uses version 3 and must start with new run names.

```powershell
python scripts/train_coco_text_cgan.py --architecture baseline --run-name coco_baseline_mismatch_seed42 --max-steps 1000 --batch-size 2 --base-channels 16 --seed 42 --device auto

python scripts/train_coco_text_cgan.py --architecture attention --run-name coco_attention_mismatch_seed42 --max-steps 1000 --batch-size 2 --base-channels 16 --seed 42 --device auto
```

Start with batch size 2 on the 4 GB RTX 3050 and verify peak allocated CUDA memory from the script output. This is a pilot for text/image alignment and early learning dynamics, not a full epoch.
