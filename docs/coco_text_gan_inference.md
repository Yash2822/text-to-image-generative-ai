# Prompt-driven COCO Text-GAN inference

This command exposes the trained COCO Text-GAN V2 generator to new user-supplied captions. It connects the existing CLIP tokenizer, projected CLIP text encoder and trained GAN generator in one inference path.

## Requirements

- The project dependencies, including PyTorch, Transformers and Pillow, are installed.
- A trusted COCO Text-GAN V2 checkpoint produced by \`scripts/train_coco_text_gan_v2.py\` is available.
- The checkpoint's CLIP model is cached locally or can be downloaded from Hugging Face.
- The checkpoint's model signature and EMA generator weights are intact.

The command does not start training, modify a checkpoint, or require ZeroGPU. It runs on the configured local CPU or CUDA device. CPU inference is supported but slower.

## Generate from a new caption

Run from the repository root:

\`\`\`powershell
python scripts/generate_coco_text_gan.py \`
  --checkpoint "$HOME\coco_text_gan_runs\<run-name>\checkpoint_latest.pt" \`
  --prompt "A brown dog running through green grass" \`
  --samples-per-prompt 2 \`
  --seed 42 \`
  --device auto \`
  --output-dir "outputs\coco_text_gan\dog_prompt"
\`\`\`

Multiple captions can be supplied by repeating \`--prompt\`:

\`\`\`powershell
python scripts/generate_coco_text_gan.py \`
  --checkpoint "$HOME\coco_text_gan_runs\<run-name>\checkpoint_latest.pt" \`
  --prompt "A brown dog running through green grass" \`
  --prompt "A red bus parked beside a city street" \`
  --samples-per-prompt 1 \`
  --seed 42 \`
  --device auto \`
  --output-dir "outputs\coco_text_gan\multi_prompt"
\`\`\`

The output directory must not already exist. This prevents accidental replacement of earlier generated evidence.

## Pipeline

1. Read the checkpoint and validate its format, architecture and model signature.
2. Restore the EMA generator, not the transient training generator.
3. Tokenize each caption with the checkpoint's configured Hugging Face CLIP tokenizer.
4. Encode captions with \`CLIPTextModelWithProjection\`, matching the projected text representation used during GAN training.
5. L2-normalize the text features and validate their dimension against the checkpoint.
6. Create seeded latent noise and generate RGB images from each caption embedding.
7. Save each image and a \`metadata.json\` record containing prompts, seed, checkpoint step, architecture, model ID, device and output filenames.

The command supports both the baseline and spatial-attention checkpoint architectures. The architecture is read from the checkpoint and is not selected independently at inference time.

## Evidence and interpretation

The generated PNGs demonstrate that a new caption can pass through preprocessing, embedding creation and GAN inference. They do not establish image quality. The final project report's paired evaluation remains the source for the recorded quality comparison, where the baseline did not demonstrate competitive semantic image generation.

For the existing fixed-prompt baseline/attention comparison, see [Six-Task Showcase Runner](six_task_showcase.md). For training and checkpoint creation, see [COCO Text-GAN V2 training](coco_text_cgan_training.md).
