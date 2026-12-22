# Internship task alignment and evidence checklist

The internship portal's six task descriptions use a different order from the repository's original engineering work packages. This document maps each portal task to the implementation and evidence so the two numbering systems are not confused.

## Portal task 1: Refine a pretrained text-to-image model with a custom dataset

**Implementation:** Stable Diffusion 1.5 adapted with parameter-efficient LoRA using a deterministic subset of COCO 2017 image-caption pairs.

**Primary code and documentation:**
- \`scripts/train_sd15_coco_lora.py\`
- \`src/training/sd_lora_trainer.py\`
- \`src/training/sd_lora_cache.py\`
- \`src/inference/sd_lora_pipeline.py\`
- [Stable Diffusion 1.5 + COCO LoRA](../SD15_COCO_LORA_README.md)

**Recorded evidence:** 5,000 caption-image rows, 256-pixel training crops, rank-4 LoRA, 2,000 optimizer steps, adapter export, and paired evaluation against the base model.

**Interpretation:** This is LoRA adaptation of the UNet attention projections, not full-model fine-tuning. The recorded paired CLIP alignment score did not show an aggregate improvement over base SD 1.5. The adapter and training checkpoints are external to Git, so provide the adapter or local run artifacts separately if the portal explicitly requires them.

## Portal task 2: Create a label-conditioned CGAN

**Implementation:** The 64×64 grayscale shape CGAN conditions generation on integer class labels for circles, squares and triangles.

**Primary code and evidence:**
- \`src/models/cgan_generator.py\`
- \`src/models/cgan_discriminator.py\`
- \`src/data/cgan_dataset.py\`
- \`scripts/train_cgan.py\`
- \`scripts/generate_cgan_samples.py\`
- \`evaluation_results/\`

The checked-in evaluation directory includes generated sample grids, class-conditional sensitivity, geometry-distribution comparisons, diversity analysis and classifier-based evaluation. This is the portal's label-conditioned shape task. It is distinct from the later COCO caption-conditioned GAN.

## Portal task 3: Preprocess text and create embeddings

**Implementation:** Hugging Face CLIP tokenization and frozen text encoding.

**Primary code and evidence:**
- \`src/text/preprocessing.py\`
- \`src/text/tokenizer.py\`
- \`src/text/clip_encoder.py\`
- \`src/text/clip_alignment_encoder.py\`
- \`scripts/validate_text_embeddings.py\`
- \`tests/test_text_tokenizer.py\`
- \`tests/test_text_encoder.py\`

The token-level CLIP text encoder returns finite representations with the documented shape \`(batch, 77, 512)\`. The COCO GAN V2 uses CLIP's projected text embeddings in the shared image-text space. Stable Diffusion 1.5 uses its own model-specific tokenizer and text encoder; the two embedding contracts are not interchangeable.

## Portal task 4: Load, inspect and analyze a public dataset

**Implementation:** COCO 2017 annotation and image audit, statistics, visualizations and representative image-caption samples.

**Primary code and documentation:**
- \`scripts/audit_coco_dataset.py\`
- \`src/data/coco_annotations.py\`
- \`src/data/coco_statistics.py\`
- \`src/data/coco_validation.py\`
- \`src/data/coco_visualization.py\`
- [COCO dataset audit guide](task1_coco_audit.md)

The audit reports image, category, object-annotation and caption counts, caption-length statistics, captions-per-image, image dimensions and file-integrity checks. It creates charts and representative image-caption samples. The original full train/validation audit is described in the final report. The later Showcase Runner checks representative image samples and must not be presented as a replacement for that full audit.

**Evidence action:** COCO source data and generated audit outputs are not committed as a full dataset bundle. Retain the original local audit report, JSON summary, figures and sample manifest. If the portal requests these artifacts, attach the actual outputs rather than relying only on the repository description.

## Portal task 5: Add attention to a GAN

**Implementation:** Spatial self-attention in the COCO Text-GAN V2 generator and discriminator.

**Primary code and documentation:**
- \`src/models/self_attention.py\`
- \`src/models/coco_text_gan_v2.py\`
- \`scripts/train_coco_text_gan_v2.py\`
- [Attention design](coco_text_cgan_attention.md)
- [Training experiment](coco_text_cgan_training.md)

The attention model was evaluated against a matched baseline. The recorded eight-prompt CLIP comparison favoured the baseline. This task demonstrates implementation and evaluation of spatial self-attention; it does not establish that attention improved image quality. The implementation is spatial self-attention, not token-level cross-attention.

## Portal task 6: Integrate GAN generation, text preprocessing and text embeddings

**Implementation:** The COCO Text-GAN V2 training path and prompt-driven inference command connect caption tokenization, projected CLIP embeddings and GAN image generation.

**Primary code and documentation:**
- \`scripts/train_coco_text_gan_v2.py\`
- \`scripts/generate_coco_text_gan.py\`
- [Prompt-driven COCO Text-GAN inference](coco_text_gan_inference.md)
- \`app/project_showcase.py\`
- [Six-task Showcase Runner](six_task_showcase.md)

The prompt-driven inference command accepts new captions, restores the EMA generator from a trained baseline or attention checkpoint, creates matching CLIP text embeddings, generates RGB images and writes metadata. The Gradio application separately exposes base SD 1.5 and the experimental COCO LoRA; it does not currently expose the COCO GAN as a selectable UI backend.

## Final submission checks

- Confirm the portal's exact file/link requirements for each task.
- Retain original local COCO audit outputs and the trained LoRA/GAN checkpoint artifacts if they are requested.
- Re-run the prompt-driven GAN inference command against the actual local checkpoint and keep its generated PNGs and metadata as evidence.
- Recheck the temporary Gradio URL immediately before evaluation; it is not permanent hosting.
- Ensure public repository links open without authentication.
- Disclose AI/tool assistance if the portal or mentor instructions require it, and be prepared to explain and reproduce the implementation.
- Do not describe the GAN, attention or LoRA experiments as quality improvements when the recorded evaluations did not demonstrate those improvements.
