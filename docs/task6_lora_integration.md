# Task 6 integration design

## Design decisions

- Reuse `StableDiffusionUI`; no parallel Gradio app is introduced.
- Base SD 1.5 remains the default/reference backend.
- The COCO LoRA backend is optional and clearly marked experimental because the frozen experiment did not show an aggregate CLIP-score improvement.
- The supported generation choices are Base SD 1.5 and the experimental SD 1.5 COCO LoRA backend.
- The app continues to load only one full pipeline at a time, protected by its existing re-entrant lock.
- Backend switching releases the previous pipeline and clears the CUDA cache before loading the next one.
- Missing/invalid LoRA adapters fail visibly. A failed LoRA selection never silently runs the base model.
- The LoRA wrapper now supports the same generation, scheduler, saving and memory-reporting interface as the base wrapper. Its old `generate(...)` entry point remains as a compatibility alias for Task 5 scripts.
- LoRA scale is forwarded using `cross_attention_kwargs={"scale": value}` for the SD 1.5 UNet attention adapter. The supported range exposed in the UI is 0.0–2.0.
- Sequential CPU offloading remains enabled for CUDA. This is the selected profile for the 4 GB RTX 3050; it trades inference speed for reduced GPU memory pressure.
- VAE slicing is enabled using `pipe.vae.enable_slicing()` rather than the deprecated pipeline-level alias.
- The Gradio queue is bounded at two pending events and the existing common concurrency group remains limited to one operation.
- The application explicitly launches with `share=False` by default. The command-line `--share` switch is an opt-in for a temporary Gradio tunnel; it does not provide permanent hosting.

## Interface contract

Both base and LoRA generators provide:

- `generate_image(prompt, negative_prompt, width, height, num_inference_steps, guidance_scale, scheduler, seed, ...)`
- `save_image(image, metadata)`
- `get_memory_usage()`
- `device`, `dtype`, and `offload_strategy`

The LoRA generator additionally accepts `lora_scale`, reports the adapter path and model revision, and provides the compatibility method `generate(...)` for existing Task 5 scripts.

## Why the GANs are not part of the live generation selector

The GAN variants remain in the repository and final experiment report. Their COCO text-conditioning quality was inadequate, and the attention V2 model scored below the baseline on the eight-prompt evaluation. Adding them to the end-user generation UI would imply a quality level they did not demonstrate and would add model-loading paths to the constrained 4 GB device. They should be documented as experimental research outputs, not live production-quality choices.

## Acceptance criteria

- Base SD 1.5 is selected by default.
- LoRA can be initialized from the configured adapter folder.
- Switching backends never keeps two complete pipelines resident at once.
- A missing or invalid adapter produces an explicit error and no fallback.
- LoRA strength is adjustable and recorded in generation metadata.
- Prompt, negative prompt, size, steps, CFG, scheduler, seed, save and history controls remain available.
- Queue size is bounded; GPU events remain serialized.
- The full mocked test suite passes.
- One real base and one real LoRA generation succeed through the local Gradio UI on the user's Windows/CUDA environment.
