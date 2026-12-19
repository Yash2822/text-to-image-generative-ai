# COCO text-conditioned CGAN integration

## Why this is a separate model path

The existing `CGANGenerator` / `CGANDiscriminator` pair is a 64x64 grayscale
shape-generation baseline conditioned on one of three integer shape labels.
Its current synthetic dataset contains circles, squares and triangles. The
COCO caption pipeline instead yields 256x256 RGB photographs and CLIP caption
features. Those interfaces are not interchangeable.

This integration therefore adds `COCOTextCGANGenerator` and
`COCOTextCGANDiscriminator` alongside the original classes. The original shape
models, tests and checkpoints are not modified.

## Conditioning design

`CLIPTextEncoder` returns token-level hidden states shaped `[B, 77, 512]` and
an attention mask shaped `[B, 77]`. The new model performs masked mean pooling,
so padding tokens do not contribute to the caption vector. The generator
projects the pooled feature and uses feature-wise affine modulation in each
upsampling block. The discriminator uses a projection-discriminator score:
an unconditional real/fake score plus the compatibility between visual and
projected text features.

This is a global-vector conditioning baseline, not token-level cross-attention.
It remains compatible with the planned self-attention enhancement in the GAN
feature maps.

## Important inference-mode detail

`CLIPTextEncoder.encode()` runs under `torch.inference_mode()`. Its output is
therefore an inference tensor. A trainable linear text-conditioning layer
needs to save its input for backward, so the trainer moves the embeddings to
the target device and creates a detached clone before the GAN update. This
prevents PyTorch's "Inference tensors cannot be saved for backward" error.

## Initial hardware settings

The model defaults in the smoke test are intentionally conservative for a
4 GB GPU:

- COCO image resolution: 256x256 RGB, matching `configs/coco_caption.yaml`.
- Batch size: 1.
- Base channels: 16.
- CLIP text encoder: frozen; gradients update only the GAN.

Do not start full training immediately after the smoke test. First confirm
that the one-step test completes on the target GPU and record peak VRAM. Then
profile batch size and model width before selecting training settings.

## Run

Extract the update ZIP at the repository root, preserving its `src`, `tests`,
`scripts` and `docs` directories. Then run focused tests:

```powershell
pytest tests/test_coco_text_cgan.py -q
```

Run the real one-batch CUDA smoke test:

```powershell
python scripts/smoke_test_coco_text_cgan.py --split train --device auto --batch-size 1 --base-channels 16
```

The script loads a real COCO batch, runs it through the existing tokenizer and
frozen CLIP encoder, then performs one discriminator update and one generator
update. A pass verifies plumbing and gradients, not that the GAN has learned
to generate semantically correct images.

## Training status

This milestone does not yet provide a full training loop, checkpoint/resume
workflow, sample-grid evaluation, FID/CLIP-score evaluation, or self-attention.
Those follow after the target-GPU smoke test and architecture review.
