"""Gradio application for the Stable Diffusion text-to-image baseline.

The model is shared by the local application process. Generation history is
stored in Gradio State, making it session-specific rather than global across
all browser sessions.
"""
from __future__ import annotations

import gc
import math
import threading
from typing import Optional

import gradio as gr
import torch
from PIL import Image

from src.inference.diffusion_pipeline import (
    SCHEDULER_INFO,
    StableDiffusionGenerator,
)
from src.utils.config import InferenceConfig, load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

MODEL_CHOICES = {
    "Stable Diffusion 1.5 (Recommended)": "runwayml/stable-diffusion-v1-5",
    "Stable Diffusion 2.1": "stabilityai/stable-diffusion-2-1",
}
DEVICE_CHOICES = {
    "Auto (Recommended)": "auto",
    "GPU (CUDA)": "cuda",
    "CPU (Slower)": "cpu",
}
MAX_HISTORY_ITEMS = 10
MAX_SEED = 2**32 - 1
GalleryItems = list[tuple[Image.Image, str]]


class StableDiffusionUI:
    """Owns the shared model lifecycle and builds the Gradio interface."""

    def __init__(self, base_config: InferenceConfig | None = None):
        self.base_config = base_config or InferenceConfig()
        self.generator: Optional[StableDiffusionGenerator] = None
        self._active_config_key: tuple[str, str] | None = None
        self._model_lock = threading.RLock()

    @staticmethod
    def _release_cuda_cache() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _unload_generator(self) -> None:
        """Release the currently loaded model before a replacement is loaded."""
        old_generator = self.generator
        self.generator = None
        self._active_config_key = None

        if old_generator is not None:
            del old_generator

        self._release_cuda_cache()

    def initialize_generator(
        self,
        model_choice: str,
        device_choice: str,
    ) -> str:
        """Load a selected model, avoiding redundant reloads."""
        if model_choice not in MODEL_CHOICES:
            return f"Initialization failed: unsupported model choice {model_choice!r}."

        if device_choice not in DEVICE_CHOICES:
            return f"Initialization failed: unsupported device choice {device_choice!r}."

        model_id = MODEL_CHOICES[model_choice]
        device = DEVICE_CHOICES[device_choice]
        config_key = (model_id, device)

        with self._model_lock:
            if self.generator is not None and self._active_config_key == config_key:
                return (
                    f"Model is already initialized.\n"
                    f"Model: {model_id}\nDevice: {device}"
                )

            # The 4 GB target GPU and host RAM are both constrained. Unload
            # the old pipeline before loading another model to avoid holding
            # two complete sets of model weights simultaneously.
            self._unload_generator()

            config = InferenceConfig(
                pretrained_model_id=model_id,
                device=device,
                default_scheduler=self.base_config.default_scheduler,
                output_dir=self.base_config.output_dir,
            )

            try:
                generator = StableDiffusionGenerator(config=config)
                self.generator = generator
                self._active_config_key = config_key
                memory_info = generator.get_memory_usage()

                return (
                    "Model loaded successfully.\n"
                    f"Model: {model_id}\n"
                    f"Device: {generator.device}\n"
                    f"Offload strategy: {generator.offload_strategy}\n"
                    f"Memory information: {memory_info}"
                )
            except Exception as exc:
                self.generator = None
                self._active_config_key = None
                self._release_cuda_cache()
                logger.exception("Model initialization failed")
                return f"Initialization failed: {exc}"

    @staticmethod
    def _resolve_integer_parameter(value: int | float, name: str) -> int:
        """Accept integer-valued UI numbers without silently truncating them."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a whole number.")
        if not math.isfinite(float(value)) or not float(value).is_integer():
            raise ValueError(f"{name} must be a whole number.")
        return int(value)

    @staticmethod
    def _resolve_seed(seed: int | float | None) -> int | None:
        """Translate the UI's -1 sentinel into a random seed.

        Gradio Number inputs may arrive as floats, so accept integral floats
        but reject fractional values rather than silently truncating them.
        """
        if seed is None:
            return None
        if isinstance(seed, bool) or not isinstance(seed, (int, float)):
            raise ValueError("Seed must be a whole number or -1 for random.")
        if not math.isfinite(float(seed)) or not float(seed).is_integer():
            raise ValueError("Seed must be a whole number or -1 for random.")

        resolved = int(seed)
        if resolved == -1:
            return None
        if not 0 <= resolved <= MAX_SEED:
            raise ValueError(f"Seed must be -1 or between 0 and {MAX_SEED}.")
        return resolved

    @staticmethod
    def _format_generation_info(metadata: dict) -> str:
        prompt = metadata.get("prompt", "")
        prompt_preview = prompt[:100] + ("..." if len(prompt) > 100 else "")
        return (
            "Generation complete.\n\n"
            f"Model: {metadata.get('model_id', 'Unknown')}\n"
            f"Prompt: {prompt_preview}\n"
            f"Size: {metadata.get('width')} x {metadata.get('height')}\n"
            f"Steps: {metadata.get('steps')}\n"
            f"Guidance scale: {metadata.get('guidance_scale')}\n"
            f"Scheduler: {metadata.get('scheduler')}\n"
            f"Seed: {metadata.get('seed')}\n"
            f"Generation time: {metadata.get('generation_time')}s\n"
            f"Device: {metadata.get('device')} ({metadata.get('dtype')})\n"
            f"Offload: {metadata.get('offload_strategy', 'Unknown')}"
        )

    def generate_image(
        self,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        guidance: float,
        scheduler: str,
        seed: int | float,
        save_image: bool,
        history: GalleryItems | None = None,
    ) -> tuple[Image.Image | None, str, str, GalleryItems, GalleryItems]:
        """Generate an image and update the calling session's gallery history."""
        history_items: GalleryItems = list(history or [])

        with self._model_lock:
            if self.generator is None:
                return (
                    None,
                    "Please initialize the model first.",
                    "",
                    history_items,
                    history_items,
                )

            try:
                resolved_seed = self._resolve_seed(seed)
                resolved_width = self._resolve_integer_parameter(width, "Width")
                resolved_height = self._resolve_integer_parameter(height, "Height")
                resolved_steps = self._resolve_integer_parameter(steps, "Inference steps")

                image, metadata = self.generator.generate_image(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=resolved_width,
                    height=resolved_height,
                    num_inference_steps=resolved_steps,
                    guidance_scale=float(guidance),
                    scheduler=scheduler,
                    seed=resolved_seed,
                )

                info_text = self._format_generation_info(metadata)
                saved_path = ""

                if save_image:
                    try:
                        saved_path = self.generator.save_image(image, metadata)
                    except Exception as save_exc:
                        logger.exception("Generated image could not be saved")
                        saved_path = f"Save failed: {save_exc}"

                prompt_caption = metadata.get("prompt", "").strip()
                if len(prompt_caption) > 72:
                    prompt_caption = prompt_caption[:69] + "..."
                caption = f"{prompt_caption} | seed {metadata.get('seed')}"

                updated_history = (
                    history_items + [(image, caption)]
                )[-MAX_HISTORY_ITEMS:]

                return (
                    image,
                    info_text,
                    saved_path,
                    updated_history,
                    updated_history,
                )

            except Exception as exc:
                logger.exception("Image generation failed")
                return (
                    None,
                    f"Generation failed: {exc}",
                    "",
                    history_items,
                    history_items,
                )

    @staticmethod
    def clear_history(
        history: GalleryItems | None = None,
    ) -> tuple[GalleryItems, GalleryItems]:
        """Clear only the current browser session's generation history."""
        del history
        return [], []

    @staticmethod
    def get_example_prompts() -> list[list[str]]:
        return [
            [
                "a serene mountain landscape at sunrise, cinematic photograph",
                "blurry, low quality, distorted",
            ],
            [
                "portrait of a wise old wizard, fantasy digital painting",
                "ugly, deformed, blurry",
            ],
            [
                "cyberpunk cityscape at night, neon lights, futuristic architecture",
                "daytime, low quality",
            ],
        ]

    @staticmethod
    def show_scheduler_info(scheduler: str) -> str:
        name, description = SCHEDULER_INFO.get(
            scheduler, ("Unknown", "No information available")
        )
        return f"{name}: {description}"

    def get_memory_info(self) -> str:
        with self._model_lock:
            if self.generator is None:
                return "Model not loaded."

            try:
                info = self.generator.get_memory_usage()
            except Exception as exc:
                logger.exception("Could not retrieve memory information")
                return f"Memory query failed: {exc}"

            if "allocated_gb" in info:
                return (
                    f"Allocated: {info['allocated_gb']:.2f} GB | "
                    f"Reserved: {info['reserved_gb']:.2f} GB | "
                    f"Peak allocated: {info['max_allocated_gb']:.2f} GB | "
                    f"Total: {info['total_gb']:.2f} GB"
                )
            return info.get("note", "CPU memory tracking is unavailable.")

    def create_interface(self) -> gr.Blocks:
        """Construct the Gradio UI; model loading remains user-triggered."""
        with gr.Blocks(
            title="Text-to-Image Generator",
        ) as interface:
            gr.Markdown(
                "# Text-to-Image Generator\n"
                "Generate images from natural-language prompts using "
                "Stable Diffusion."
            )

            with gr.Row():
                with gr.Column():
                    model_choice = gr.Dropdown(
                        choices=list(MODEL_CHOICES),
                        value=list(MODEL_CHOICES)[0],
                        label="Model",
                    )
                    device_choice = gr.Dropdown(
                        choices=list(DEVICE_CHOICES),
                        value=list(DEVICE_CHOICES)[0],
                        label="Device",
                    )
                    init_btn = gr.Button(
                        "Initialize Model", variant="primary"
                    )
                    init_status = gr.Textbox(
                        label="Initialization Status",
                        lines=4,
                        interactive=False,
                    )
                with gr.Column():
                    memory_btn = gr.Button("Check Memory Usage")
                    memory_info = gr.Textbox(
                        label="Memory Information",
                        lines=3,
                        interactive=False,
                    )

            prompt = gr.Textbox(label="Prompt", lines=3)
            negative_prompt = gr.Textbox(
                label="Negative Prompt", lines=2
            )
            generate_btn = gr.Button(
                "Generate Image", variant="primary"
            )

            with gr.Accordion("Advanced Settings", open=False):
                with gr.Row():
                    width = gr.Slider(
                        256, 1024, 512, step=64, label="Width"
                    )
                    height = gr.Slider(
                        256, 1024, 512, step=64, label="Height"
                    )
                with gr.Row():
                    steps = gr.Slider(
                        10, 100, 20, step=1, label="Inference Steps"
                    )
                    guidance = gr.Slider(
                        1.0, 20.0, 7.5, step=0.5,
                        label="Guidance Scale",
                    )
                scheduler = gr.Dropdown(
                    choices=list(SCHEDULER_INFO),
                    value=self.base_config.default_scheduler,
                    label="Scheduler",
                )
                scheduler_info = gr.Textbox(
                    label="Scheduler Information",
                    interactive=False,
                    lines=2,
                )
                with gr.Row():
                    seed = gr.Number(
                        value=-1,
                        precision=0,
                        label="Seed (-1 = random)",
                    )
                    save_image_checkbox = gr.Checkbox(
                        True, label="Save Generated Images"
                    )

            output_image = gr.Image(
                label="Generated Image", type="pil"
            )
            generation_info = gr.Textbox(
                label="Generation Information",
                lines=10,
                interactive=False,
            )
            saved_path = gr.Textbox(
                label="Saved File Path",
                interactive=False,
            )

            gr.Markdown("## Generation History")
            history_state = gr.State(value=[])
            with gr.Row():
                history_gallery = gr.Gallery(
                    label="Recent generations",
                    columns=5,
                    height="auto",
                )
                clear_history_btn = gr.Button("Clear History")

            init_btn.click(
                fn=self.initialize_generator,
                inputs=[model_choice, device_choice],
                outputs=init_status,
                concurrency_limit=1,
                concurrency_id="model-and-generation",
            )
            generate_btn.click(
                fn=self.generate_image,
                inputs=[
                    prompt,
                    negative_prompt,
                    width,
                    height,
                    steps,
                    guidance,
                    scheduler,
                    seed,
                    save_image_checkbox,
                    history_state,
                ],
                outputs=[
                    output_image,
                    generation_info,
                    saved_path,
                    history_gallery,
                    history_state,
                ],
                concurrency_limit=1,
                concurrency_id="model-and-generation",
            )
            clear_history_btn.click(
                fn=self.clear_history,
                inputs=history_state,
                outputs=[history_gallery, history_state],
            )
            scheduler.change(
                fn=self.show_scheduler_info,
                inputs=scheduler,
                outputs=scheduler_info,
            )
            memory_btn.click(
                fn=self.get_memory_info,
                outputs=memory_info,
                concurrency_limit=1,
                concurrency_id="model-and-generation",
            )

        return interface


def main() -> None:
    config = load_config("configs/sd_baseline.yaml")
    ui = StableDiffusionUI(base_config=config.inference)
    interface = ui.create_interface()
    interface.queue(default_concurrency_limit=1).launch(
        theme=gr.themes.Soft()
    )


if __name__ == "__main__":
    main()
