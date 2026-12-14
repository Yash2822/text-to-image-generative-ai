# COCO text-conditioned GAN with spatial self-attention

## Design

This is an additive Task 4 model variant. It does not modify the Task 3
`COCOTextCGANGenerator`, `COCOTextCGANDiscriminator`, trainer, or their
checkpoints. The new generator and discriminator subclass the Task 3 models,
so they retain the same forward signatures and can use the existing trainer.

`SelfAttention2d` uses spatial self-attention with queries at full feature-map
resolution and keys/values from a 2x average-pooled feature map. This reduces
the attention matrix size by a factor of four. Its residual scale (`gamma`) is
initialized to zero, making the layer an exact identity at initialization and
letting training learn how much attention to introduce.

For 256x256 inputs:

- Generator attention is applied after the third upsampling block, at 32x32
  with the default architecture's 32 feature channels.
- Discriminator attention is applied after the fourth downsampling stage, at
  16x16 with 128 feature channels when `base_channels=16`.

The attention matrix sizes at these stages are respectively 1024x256 and
256x64 per sample, rather than full 1024x1024 or 256x256 matrices.

## What remains unchanged

- CLIP tokenizer, encoder, text embedding dimension and attention mask.
- Masked-mean global text conditioning.
- Generator and projection-discriminator text conditioning mechanisms.
- BCE-with-logits adversarial training objective and the existing trainer.
- COCO DataLoader and image transforms.
- Task 3 baseline model and checkpoints.

This implements spatial self-attention, not token-level cross-attention.

## Validation

First run the focused CPU tests:

```powershell
pytest tests/test_coco_text_cgan_attention.py -q
```

Then run the real COCO + CLIP + GAN CUDA smoke test. Start with batch size 1
and base channels 16 on a 4 GB GPU:

```powershell
python scripts/smoke_test_coco_text_cgan_attention.py --split train --device auto --batch-size 1 --base-channels 16
```

The smoke test verifies one discriminator update and one generator update.
It does not prove image quality or successful convergence. Compare peak CUDA
memory with the Task 3 baseline before attempting larger settings or full
training.

## Scope boundary

This package does not start full training, add checkpoint/resume logic, or
claim an improvement in FID/CLIP score. Those require a controlled experiment
with matched seeds, data order, training budget and evaluation prompts.
