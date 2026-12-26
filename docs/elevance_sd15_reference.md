# Stable Diffusion 1.5 reference path (ElevanceSkills reproduction)

## What was inspected

The newest directly relevant public six-task ElevanceSkills submission found during this review is:

- [`Abdulamras24/AI-Text-to-Image-Generation`](https://github.com/Abdulamras24/AI-Text-to-Image-Generation) (last push: 9 October 2026). Its Task 1 uses the pretrained Stable Diffusion 1.5 pipeline and a rank-4 LoRA trained for one epoch on 1,071 Digimon BLIP image-caption pairs. Its Task 6 is a five-epoch, 64x64 Flickr8k GAN prototype. The repository itself describes the GAN experiments as proof-of-concept and explicitly says the tasks are not one unified executable model.
- [`Shannuboost/ElevanceSkills-GenAI-Text-to-Image-Generator`](https://github.com/Shannuboost/ElevanceSkills-GenAI-Text-to-Image-Generator) (last push: 8 August 2026). Its working inference path loads unmodified Stable Diffusion 1.5, generates 512x512 images with 25 denoising steps and classifier-free guidance 7.5. Its notebook reports 3/3 prompt-generation executions returning 512x512 RGB images. These checks establish that inference ran, not that semantic image quality was benchmarked. Dataset/custom-training steps are not complete in that notebook.

The second path is the appropriate quality baseline for general prompts. The Digimon LoRA is deliberately not bundled or enabled: it is trained on a narrow cartoon-character dataset and is not a general COCO adapter. The Task 6 GAN checkpoints are also excluded because the repository documents them as low-quality proof-of-concept outputs.

## Reproduction choices

This project already had a stronger engineering wrapper around pretrained SD 1.5: it keeps the safety checker enabled, uses safetensors, supports reproducible seeds, logs metadata and enables sequential CPU offload on CUDA. Those protections are retained. The preset below matches the public reference inference settings while using the model's current Hugging Face mirror ID.

- Model: `stable-diffusion-v1-5/stable-diffusion-v1-5`
- Scheduler: PNDM (the checkpoint repository's `scheduler_config.json` declares `PNDMScheduler`)
- Resolution: 512x512
- Inference steps: 25
- Guidance scale: 7.5
- Seed: 42 by default in the command below
- Fine-tuning: none

The [current Hugging Face model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) identifies this repository as a mirror of the deprecated `runwayml/stable-diffusion-v1-5` checkpoint. The model repository's [scheduler configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/scheduler/scheduler_config.json) specifies PNDM.

## Run

```powershell
python -m scripts.smoke_test_sd `
  --config configs/elevance_sd15_reference.yaml `
  --prompt "a red sports car driving along a winding mountain road, cinematic photography" `
  --steps 25 `
  --guidance-scale 7.5 `
  --width 512 `
  --height 512 `
  --seed 42
```

The script writes a PNG, a text metadata file and a JSON metadata file under `outputs/elevance_sd15_reference/baseline/`. It uses the repository's sequential CPU offload path on CUDA rather than moving the entire pipeline to the GPU at once.

## Important limits

This is a reproduction of the pretrained Stable Diffusion 1.5 inference method, not a reproduction of the other students' private runtime environment or their exact output pixels. Exact images vary with the model revision, Diffusers/PyTorch/CUDA versions, seed handling and scheduler implementation. This does not claim that the other repository's LoRA improves general prompt quality.
