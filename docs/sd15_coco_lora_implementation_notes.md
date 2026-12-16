# Implementation notes

## Base model identity

The workflow defaults to `stable-diffusion-v1-5/stable-diffusion-v1-5`, the current Diffusers-compatible SD 1.5 mirror. The former `runwayml/stable-diffusion-v1-5` Hub repository is deprecated. If the base model ID changes, cache identity and resume validation intentionally force a new cache/run.

## Training objective

For a captioned image, the frozen SD 1.5 VAE maps the normalized image to a scaled latent. The frozen SD text encoder maps the caption to token embeddings. A random diffusion timestep and Gaussian noise are sampled. The frozen UNet, augmented with trainable LoRA adapters on `to_q`, `to_k`, `to_v`, and `to_out.0`, predicts either epsilon or velocity according to the pretrained scheduler configuration. The objective is mean squared error against that scheduler target.

Only LoRA parameters are optimized. This is UNet-attention adaptation, not full UNet fine-tuning and not text-encoder LoRA.

## Memory boundary

1. Load VAE, cache scaled latents to CPU, release VAE.
2. Load text encoder, cache token embeddings to CPU, release text encoder.
3. Load scheduler and UNet, inject LoRA, and train the UNet on GPU.
4. In inference, load the full pipeline, inject adapter, and use sequential CPU offload plus VAE slicing.

This avoids retaining VAE, text encoder, and trainable UNet on the 4 GB GPU at the same time during the cache stage.

## Reproducibility boundaries

- Caption-pair selection is seeded.
- The dataset fingerprint includes source directories, sampled caption/image IDs, caption text, image sizes, modification times, resolution, and seed.
- VAE posterior sampling is seeded.
- Training saves CPU sampler RNG, Python RNG, PyTorch CPU RNG, and CUDA RNG states with each checkpoint.
- To obtain model-weight reproducibility across Hub revisions, set `model_revision` to a specific commit hash in the YAML or CLI.

Exact bit-for-bit reproducibility is not promised across different CUDA/PyTorch/GPU versions.

## Known experimental limits

- 5,000 caption rows are a bounded subset, not full COCO training.
- Center crop can remove peripheral objects from wide/tall images.
- Training at 256 trades spatial detail for VRAM feasibility.
- A generic COCO LoRA may shift the pretrained model rather than universally improve prompt adherence. Paired base-vs-LoRA image review and CLIP comparison are required before claiming improvement.
- LoRA quality depends on a real smoke test and a full evaluation, neither of which can be run in this CPU-only package validation environment.
