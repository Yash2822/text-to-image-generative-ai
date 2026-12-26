"""Gradio application for the Stable Diffusion text-to-image baseline.

The model is shared by the local application process. Generation history is
stored in Gradio State, making it session-specific rather than global across
all browser sessions.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import threading
import zipfile
from datetime import datetime
from uuid import uuid4
from pathlib import Path
from typing import Optional

import gradio as gr
import torch
from PIL import Image

from src.inference.diffusion_pipeline import (
    SCHEDULER_INFO,
    StableDiffusionGenerator,
)
from src.inference.sd_lora_pipeline import StableDiffusionLoRAGenerator
from src.utils.config import InferenceConfig, load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

SD15_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LORA_MODEL_CHOICE = "Stable Diffusion 1.5 + COCO LoRA (Experimental)"
DEFAULT_LORA_ADAPTER_DIR = (
    os.environ.get("SD15_COCO_LORA_ADAPTER_DIR", "").strip()
    or str(Path.home() / "sd_lora_runs" / "sd15_coco_lora" / "adapter")
)
MODEL_CHOICES = {
    "Stable Diffusion 1.5 (Recommended)": SD15_MODEL_ID,
}
DEVICE_CHOICES = {
    "Auto (Recommended)": "auto",
    "GPU (CUDA)": "cuda",
    "CPU (Slower)": "cpu",
}
MAX_HISTORY_ITEMS = 30
MAX_SEED = 2**32 - 1
GalleryItems = list[tuple[Image.Image | str, str]]
HistoryRecords = list[dict[str, object]]

APP_CSS = """
.app-header { padding: 1rem 1.25rem; border-radius: 16px; }
.section-note { opacity: 0.72; font-size: 0.92rem; }
.primary-generate button { min-height: 3.2rem; font-size: 1.05rem; }
"""

NEGATIVE_PROMPT_PRESETS = {
    "Clean / general quality": "blurry, low quality, jpeg artifacts, watermark, unwanted text, oversaturated, underexposed, overexposed",
    "Photorealistic": "cartoon, illustration, painting, 3d render, plastic texture, blurry, low resolution, watermark, text",
    "Portrait / anatomy": "deformed face, asymmetrical eyes, malformed hands, extra fingers, missing fingers, fused limbs, duplicate people, distorted anatomy, blurry",
    "Product / object": "duplicate objects, extra objects, malformed geometry, warped edges, unwanted text, watermark, blurry, low resolution",
    "Architecture / interiors": "warped perspective, crooked vertical lines, distorted geometry, duplicate windows, floating objects, blurry, watermark, text",
}

ASPECT_RATIO_PRESETS = {
    "Square 1:1 · 512 × 512": (512, 512),
    "Portrait 2:3 · 512 × 768": (512, 768),
    "Landscape 3:2 · 768 × 512": (768, 512),
    "Wide 16:9 · 768 × 432": (768, 432),
    "Story 9:16 · 432 × 768": (432, 768),
    "Custom dimensions": None,
}


class StableDiffusionUI:
    """Owns the shared model lifecycle and builds the Gradio interface."""

    def __init__(self, base_config: InferenceConfig | None = None):
        self.base_config = base_config or InferenceConfig()
        self.generator: Optional[
            StableDiffusionGenerator | StableDiffusionLoRAGenerator
        ] = None
        self._active_config_key: tuple[str, str] | None = None
        self._active_backend: str | None = None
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
        self._active_backend = None

        if old_generator is not None:
            del old_generator

        self._release_cuda_cache()

    def initialize_generator(
        self,
        model_choice: str,
        device_choice: str,
        adapter_dir: str | None = None,
    ) -> str:
        """Load one selected backend, failing visibly when a LoRA is unavailable."""
        if device_choice not in DEVICE_CHOICES:
            return f"Initialization failed: unsupported device choice {device_choice!r}."

        if model_choice == LORA_MODEL_CHOICE:
            backend = "lora"
            model_id = SD15_MODEL_ID
            raw_adapter_dir = (
                adapter_dir.strip()
                if isinstance(adapter_dir, str) and adapter_dir.strip()
                else DEFAULT_LORA_ADAPTER_DIR
            )
            resolved_adapter_dir = Path(
                os.path.expandvars(os.path.expanduser(raw_adapter_dir))
            ).resolve()
            if not resolved_adapter_dir.is_dir():
                # The dropdown now requests LoRA. Do not leave a previously
                # loaded base model active under a failed LoRA selection.
                with self._model_lock:
                    self._unload_generator()
                return (
                    "Initialization failed: COCO LoRA adapter directory does not exist: "
                    f"{resolved_adapter_dir}"
                )
            config_identity = f"lora::{model_id}::{resolved_adapter_dir}"
        elif model_choice in MODEL_CHOICES:
            backend = "base"
            model_id = MODEL_CHOICES[model_choice]
            resolved_adapter_dir = None
            config_identity = model_id
        else:
            return f"Initialization failed: unsupported model choice {model_choice!r}."

        device = DEVICE_CHOICES[device_choice]
        config_key = (config_identity, device)

        with self._model_lock:
            if self.generator is not None and self._active_config_key == config_key:
                return (
                    "Model is already initialized.\n"
                    f"Backend: {backend}\nModel: {model_id}\nDevice: {device}"
                )

            # Only one full pipeline is resident at a time. This is important
            # for the 4 GB target GPU: release the old backend before loading.
            self._unload_generator()

            try:
                if backend == "lora":
                    generator = StableDiffusionLoRAGenerator(
                        pretrained_model_id=model_id,
                        adapter_dir=resolved_adapter_dir,
                        device=device,
                        default_scheduler=self.base_config.default_scheduler,
                        output_dir=self.base_config.output_dir,
                    )
                else:
                    config = InferenceConfig(
                        pretrained_model_id=model_id,
                        device=device,
                        default_scheduler=self.base_config.default_scheduler,
                        output_dir=self.base_config.output_dir,
                    )
                    generator = StableDiffusionGenerator(config=config)

                self.generator = generator
                self._active_config_key = config_key
                self._active_backend = backend
                memory_info = generator.get_memory_usage()

                return (
                    "Model loaded successfully.\n"
                    f"Backend: {backend}\n"
                    f"Model: {model_id}\n"
                    f"Adapter: {resolved_adapter_dir or 'not used'}\n"
                    f"Device: {generator.device}\n"
                    f"Offload strategy: {generator.offload_strategy}\n"
                    f"Memory information: {memory_info}"
                )
            except Exception as exc:
                self.generator = None
                self._active_config_key = None
                self._active_backend = None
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
    def _resolve_lora_scale(value: int | float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("LoRA strength must be a number.")
        resolved = float(value)
        if not math.isfinite(resolved) or not 0.0 <= resolved <= 2.0:
            raise ValueError("LoRA strength must be between 0.0 and 2.0.")
        return resolved

    @staticmethod
    def _format_generation_info(metadata: dict) -> str:
        prompt = metadata.get("prompt", "")
        prompt_preview = prompt[:100] + ("..." if len(prompt) > 100 else "")
        return (
            "Generation complete.\n\n"
            f"Model: {metadata.get('model_id', 'Unknown')}\n"
            f"Backend: {metadata.get('backend', 'base')}\n"
            f"LoRA strength: {metadata.get('lora_scale', 'not applicable')}\n"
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

    @staticmethod
    def _resolve_session_id(session_id: str | None) -> str:
        """Return a filesystem-safe ID for one Gradio browser session."""
        raw = session_id if isinstance(session_id, str) else ""
        safe = re.sub(r"[^A-Za-z0-9_-]", "", raw).strip("_-")[:48]
        return safe or uuid4().hex[:16]

    def get_session_directory(self, session_id: str | None) -> Path:
        """Resolve the output directory for the current browser session."""
        safe_id = self._resolve_session_id(session_id)
        root = Path(os.path.expandvars(os.path.expanduser(self.base_config.output_dir)))
        return root / "sessions" / safe_id

    @staticmethod
    def _gallery_from_history(history: list | None) -> GalleryItems:
        """Build gallery entries and tolerate legacy in-memory tuple histories."""
        gallery: GalleryItems = []
        for item in history or []:
            if isinstance(item, dict):
                path = item.get("image_path")
                caption = item.get("caption", "Generated image")
                if isinstance(path, str) and path:
                    gallery.append((path, str(caption)))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                gallery.append((item[0], str(item[1])))
        return gallery[-MAX_HISTORY_ITEMS:]

    @staticmethod
    def _history_choices(history: list | None) -> list[tuple[str, str]]:
        choices = []
        for index, item in enumerate(history or [], start=1):
            if not isinstance(item, dict):
                continue
            record_id = item.get("id")
            metadata = item.get("metadata")
            if not isinstance(record_id, str) or not isinstance(metadata, dict):
                continue
            prompt = str(metadata.get("prompt", "Untitled generation")).strip()
            if len(prompt) > 48:
                prompt = prompt[:45] + "..."
            choices.append((f"{index}. {prompt} · seed {metadata.get('seed', 'random')}", record_id))
        return choices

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
        history: HistoryRecords | None = None,
        lora_scale: int | float = 1.0,
        session_id: str | None = None,
    ) -> tuple[Image.Image | None, str, str, GalleryItems, HistoryRecords]:
        """Generate and persist an image to this session's library.

        save_image is retained for callback compatibility. Images are always
        persisted so history, downloads and exact regeneration remain available.
        """
        del save_image
        history_items: HistoryRecords = list(history or [])
        gallery_before = self._gallery_from_history(history_items)

        with self._model_lock:
            if self.generator is None:
                return None, "Please initialize the model first.", "", gallery_before, history_items

            try:
                resolved_seed = self._resolve_seed(seed)
                resolved_width = self._resolve_integer_parameter(width, "Width")
                resolved_height = self._resolve_integer_parameter(height, "Height")
                resolved_steps = self._resolve_integer_parameter(steps, "Inference steps")
                resolved_guidance = float(guidance)
                if not math.isfinite(resolved_guidance) or resolved_guidance < 0:
                    raise ValueError("Guidance scale must be a finite non-negative number.")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("Prompt must not be empty.")
                if not isinstance(negative_prompt, str):
                    raise ValueError("Negative prompt must be text.")

                resolved_lora_scale = self._resolve_lora_scale(lora_scale)
                generation_kwargs = {
                    "prompt": prompt.strip(),
                    "negative_prompt": negative_prompt.strip(),
                    "width": resolved_width,
                    "height": resolved_height,
                    "num_inference_steps": resolved_steps,
                    "guidance_scale": resolved_guidance,
                    "scheduler": scheduler,
                    "seed": resolved_seed,
                }
                if self._active_backend == "lora":
                    generation_kwargs["lora_scale"] = resolved_lora_scale

                image, metadata = self.generator.generate_image(**generation_kwargs)
                metadata.setdefault("backend", self._active_backend or "base")
                generation_id = uuid4().hex[:16]
                metadata["generation_id"] = generation_id
                metadata["lora_scale"] = (
                    resolved_lora_scale if self._active_backend == "lora" else None
                )

                caption_prompt = prompt.strip()
                if len(caption_prompt) > 72:
                    caption_prompt = caption_prompt[:69] + "..."
                caption = f"{caption_prompt} | seed {metadata.get('seed')}"

                if save_image:
                    safe_session_id = self._resolve_session_id(session_id)
                    session_dir = self.get_session_directory(safe_session_id)
                    session_dir.mkdir(parents=True, exist_ok=True)
                    metadata["session_id"] = safe_session_id
                    image_path = self.generator.save_image(image, metadata, str(session_dir))
                    image_path = str(Path(image_path).resolve())
                    metadata["image_path"] = image_path
                    metadata_path = str(
                        Path(image_path).with_name(Path(image_path).stem + "_metadata.json")
                    )
                    Path(metadata_path).write_text(
                        json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
                        encoding="utf-8",
                    )
                    metadata["metadata_path"] = metadata_path
                    record = {
                        "id": generation_id,
                        "image_path": image_path,
                        "metadata_path": metadata_path,
                        "caption": caption,
                        "metadata": metadata,
                    }
                    saved_path_text = f"Image: {image_path}\\nSession folder: {session_dir}"
                else:
                    # Non-persistent calls remain visible in the current UI response only.
                    record = (image, caption)
                    saved_path_text = ""

                updated_history = (history_items + [record])[-MAX_HISTORY_ITEMS:]
                updated_gallery = self._gallery_from_history(updated_history)
                info_text = self._format_generation_info(metadata)
                saved_path_text = f"Image: {image_path}\nSession folder: {session_dir}"
                return image, info_text, saved_path_text, updated_gallery, updated_history

            except Exception as exc:
                logger.exception("Image generation failed")
                return None, f"Generation failed: {exc}", "", gallery_before, history_items

    def get_history_controls(self, history: HistoryRecords | None, session_id: str | None):
        """Refresh latest download and history selector after any history change."""
        del session_id
        history_items = list(history or [])
        latest_path = None
        for item in reversed(history_items):
            if isinstance(item, dict):
                candidate = item.get("image_path")
                if isinstance(candidate, str) and Path(candidate).is_file():
                    latest_path = candidate
                    break
        choices = self._history_choices(history_items)
        dropdown = gr.Dropdown(
            choices=choices,
            value=choices[-1][1] if choices else None,
            interactive=True,
            label="Select a generation",
        )
        return latest_path, dropdown

    @staticmethod
    def get_selected_download(selected_id: str | None, history: HistoryRecords | None) -> str | None:
        """Resolve the selected history image for Gradio's file download."""
        if not selected_id:
            return None
        for item in history or []:
            if isinstance(item, dict) and item.get("id") == selected_id:
                path = item.get("image_path")
                if isinstance(path, str) and Path(path).is_file():
                    return path
        return None

    def export_session_history(self, session_id: str | None) -> tuple[str | None, str]:
        """Export all persisted session images and sidecars as one ZIP file."""
        session_dir = self.get_session_directory(session_id)
        if not session_dir.is_dir():
            return None, "No saved generations exist in this session yet."
        files = [
            path for path in session_dir.rglob("*")
            if path.is_file() and "exports" not in path.relative_to(session_dir).parts
        ]
        image_files = [path for path in files if path.suffix.lower() == ".png"]
        if not image_files:
            return None, "No saved images exist in this session yet."

        export_dir = session_dir / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_path = export_dir / f"generation_history_{stamp}_{uuid4().hex[:8]}.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(files):
                archive.write(path, arcname=path.relative_to(session_dir))
        return str(archive_path), f"Exported {len(image_files)} image(s) with metadata."

    def regenerate_selected(
        self,
        selected_id: str | None,
        history: HistoryRecords | None,
        session_id: str | None,
    ) -> tuple[Image.Image | None, str, str, GalleryItems, HistoryRecords]:
        """Re-run the selected item with its original settings and seed."""
        record = next(
            (item for item in (history or []) if isinstance(item, dict) and item.get("id") == selected_id),
            None,
        )
        current_history = list(history or [])
        current_gallery = self._gallery_from_history(current_history)
        if record is None:
            return None, "Select a generation from history before regenerating.", "", current_gallery, current_history

        metadata = record.get("metadata")
        if not isinstance(metadata, dict):
            return None, "The selected history entry has no valid metadata.", "", current_gallery, current_history
        if self.generator is None:
            return None, "Initialize the model before regenerating this image.", "", current_gallery, current_history
        requested_backend = metadata.get("backend", "base")
        if requested_backend != (self._active_backend or "base"):
            return (
                None,
                f"This image used the {requested_backend} backend. Load that backend before regenerating it.",
                "",
                current_gallery,
                current_history,
            )

        return self.generate_image(
            prompt=str(metadata.get("prompt", "")),
            negative_prompt=str(metadata.get("negative_prompt", "")),
            width=int(metadata.get("width", 512)),
            height=int(metadata.get("height", 512)),
            steps=int(metadata.get("steps", 25)),
            guidance=float(metadata.get("guidance_scale", 7.5)),
            scheduler=str(metadata.get("scheduler", self.base_config.default_scheduler)),
            seed=int(metadata.get("seed", 42)),
            save_image=True,
            history=current_history,
            lora_scale=float(metadata.get("lora_scale") or 1.0),
            session_id=session_id,
        )

    @staticmethod
    def clear_history(history: HistoryRecords | None = None) -> tuple[GalleryItems, HistoryRecords]:
        """Clear the UI index only; persisted session files are deliberately retained."""
        del history
        return [], []

    @staticmethod
    def get_example_prompts() -> list[list[str]]:
        return [
            ["a serene mountain landscape at sunrise, cinematic photograph",
             NEGATIVE_PROMPT_PRESETS["Clean / general quality"]],
            ["portrait of a wise old wizard, fantasy digital painting",
             NEGATIVE_PROMPT_PRESETS["Portrait / anatomy"]],
            ["cyberpunk cityscape at night, neon lights, futuristic architecture",
             NEGATIVE_PROMPT_PRESETS["Clean / general quality"]],
            ["a mechanical wristwatch, macro product photography, brushed steel, precise detail",
             NEGATIVE_PROMPT_PRESETS["Product / object"]],
        ]

    @staticmethod
    def apply_negative_prompt_preset(preset: str | None, current_prompt: str) -> str:
        """Apply a reusable negative prompt without preventing later manual edits."""
        if not preset or preset == "Custom / leave unchanged":
            return current_prompt or ""
        return NEGATIVE_PROMPT_PRESETS.get(preset, current_prompt or "")

    @staticmethod
    def resolve_aspect_ratio(
        preset: str | None,
        current_width: int | float,
        current_height: int | float,
    ) -> tuple[int | float, int | float]:
        """Resolve a preset or preserve manually selected custom dimensions."""
        dimensions = ASPECT_RATIO_PRESETS.get(preset or "Custom dimensions")
        return dimensions if dimensions is not None else (current_width, current_height)

    def inspect_prompts(self, prompt: str, negative_prompt: str) -> str:
        """Report CLIP token usage and warn before SD 1.5 truncates text."""
        with self._model_lock:
            if self.generator is None:
                return (
                    "Initialize the model to inspect token usage. "
                    "Stable Diffusion 1.5 accepts up to 77 tokens per prompt."
                )

            pipe = getattr(self.generator, "pipe", None)
            tokenizer = getattr(pipe, "tokenizer", None)
            if tokenizer is None:
                return "Prompt token inspection is unavailable for the selected backend."

            max_tokens = int(getattr(tokenizer, "model_max_length", 77))

            def summarize(label: str, text: str) -> str:
                if not isinstance(text, str) or not text.strip():
                    return f"{label}: empty"

                encoded = tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                )
                input_ids = encoded["input_ids"]
                if hasattr(input_ids, "tolist"):
                    input_ids = input_ids.tolist()
                if input_ids and isinstance(input_ids[0], list):
                    input_ids = input_ids[0]
                token_count = len(input_ids)

                if token_count > max_tokens:
                    return (
                        f"{label}: {token_count}/{max_tokens} tokens. WARNING: "
                        f"approximately {token_count - max_tokens} tokens exceed "
                        "the model limit and will be truncated."
                    )
                return f"{label}: {token_count}/{max_tokens} tokens. OK."

            return "\n".join((
                summarize("Prompt", prompt),
                summarize("Negative prompt", negative_prompt),
            ))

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
        """Build the creator workspace and per-session image library."""
        with gr.Blocks(
            title="Text-to-Image Studio",
        ) as interface:
            history_state = gr.State(value=[])
            session_id_state = gr.State(value=lambda: uuid4().hex[:16])
            save_session_images = gr.State(value=True)

            gr.Markdown(
                "# Text-to-Image Studio\nCreate, compare and revisit images with Stable Diffusion 1.5.",
                elem_classes=["app-header"],
            )

            with gr.Row(equal_height=True):
                with gr.Column(scale=3):
                    model_choice = gr.Dropdown(
                        choices=list(MODEL_CHOICES) + [LORA_MODEL_CHOICE],
                        value="Stable Diffusion 1.5 (Recommended)",
                        label="Generation backend",
                    )
                    adapter_dir = gr.Textbox(
                        value=DEFAULT_LORA_ADAPTER_DIR,
                        label="COCO LoRA adapter directory",
                        info="Used only when the experimental LoRA backend is selected.",
                    )
                    device_choice = gr.Dropdown(
                        choices=list(DEVICE_CHOICES),
                        value="Auto (Recommended)",
                        label="Compute device",
                    )
                    init_btn = gr.Button("Load model", variant="primary")
                    init_status = gr.Textbox(label="Model status", lines=3, interactive=False)
                with gr.Column(scale=2):
                    memory_btn = gr.Button("Refresh GPU memory")
                    memory_info = gr.Textbox(label="Memory status", lines=3, interactive=False, value="Model not loaded.")
                    gr.Markdown(
                        "Images are stored locally in a separate folder for each browser session.",
                        elem_classes=["section-note"],
                    )

            with gr.Tabs():
                with gr.Tab("Create image"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=3):
                            prompt = gr.Textbox(
                                label="What should the image show?",
                                placeholder="Describe the subject, setting, composition, lighting and visual style...",
                                lines=5,
                                max_lines=10,
                            )
                            prompt_token_info = gr.Textbox(
                                label="Prompt token usage",
                                lines=2,
                                interactive=False,
                                value="Load the model to inspect the 77-token CLIP limit.",
                            )
                            with gr.Accordion("Negative prompt", open=True):
                                with gr.Row():
                                    negative_preset = gr.Dropdown(
                                        choices=["Custom / leave unchanged", *NEGATIVE_PROMPT_PRESETS.keys()],
                                        value="Custom / leave unchanged",
                                        label="Preset",
                                        scale=3,
                                    )
                                    apply_negative = gr.Button("Apply preset", scale=1)
                                negative_prompt = gr.Textbox(
                                    label="What should be avoided?",
                                    placeholder="Unwanted objects, visual defects, styles or artifacts...",
                                    lines=3,
                                )
                                gr.Markdown(
                                    "Presets are starting points. Edit the text freely after applying one.",
                                    elem_classes=["section-note"],
                                )
                            gr.Examples(
                                examples=self.get_example_prompts(),
                                inputs=[prompt, negative_prompt],
                                label="Prompt ideas",
                            )
                            generate_btn = gr.Button(
                                "Generate image",
                                variant="primary",
                                elem_classes=["primary-generate"],
                            )

                        with gr.Column(scale=2):
                            gr.Markdown("### Composition")
                            aspect_ratio = gr.Dropdown(
                                choices=list(ASPECT_RATIO_PRESETS),
                                value="Square 1:1 · 512 × 512",
                                label="Aspect ratio",
                            )
                            with gr.Row():
                                width = gr.Number(value=512, precision=0, minimum=256, maximum=1024, label="Width")
                                height = gr.Number(value=512, precision=0, minimum=256, maximum=1024, label="Height")
                            gr.Markdown("### Inference")
                            steps = gr.Slider(10, 60, 25, step=1, label="Inference steps")
                            guidance = gr.Slider(1.0, 15.0, 7.5, step=0.5, label="Guidance scale")
                            scheduler = gr.Dropdown(
                                choices=list(SCHEDULER_INFO),
                                value=self.base_config.default_scheduler,
                                label="Scheduler",
                            )
                            scheduler_info = gr.Textbox(label="Scheduler details", interactive=False, lines=1)
                            seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
                            lora_scale = gr.Slider(
                                0.0, 2.0, value=1.0, step=0.1,
                                label="COCO LoRA strength (experimental backend only)",
                            )

                    gr.Markdown("### Result")
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=3):
                            output_image = gr.Image(label="Generated image", type="pil", height=520)
                        with gr.Column(scale=2):
                            generation_info = gr.Textbox(label="Generation settings", lines=12, interactive=False)
                            latest_download = gr.File(label="Download latest image", interactive=False)
                            saved_path = gr.Textbox(label="Saved image and session folder", lines=3, interactive=False)

                with gr.Tab("History & downloads"):
                    gr.Markdown(
                        "### Your session library\nSelect an earlier generation to download it or reproduce it with the exact recorded settings and seed."
                    )
                    with gr.Row():
                        history_selector = gr.Dropdown(
                            choices=[], value=None, label="Select a generation",
                            interactive=True, scale=4,
                        )
                        download_selected_btn = gr.Button("Prepare download", scale=1)
                    with gr.Row():
                        regenerate_btn = gr.Button("Regenerate selected", variant="primary")
                        clear_history_btn = gr.Button("Clear gallery index")
                    history_gallery = gr.Gallery(
                        label="Recent generations", columns=3, height="auto",
                        object_fit="contain", preview=True,
                    )
                    selected_download = gr.File(label="Selected image download", interactive=False)
                    with gr.Row():
                        export_history_btn = gr.Button("Export complete session (ZIP)")
                        session_archive = gr.File(label="Download session archive", interactive=False)
                    history_status = gr.Textbox(label="Library status", interactive=False, lines=2)
                    gr.Markdown(
                        "Clearing the gallery removes only the in-browser index. PNGs and metadata remain in the session folder and can still be exported.",
                        elem_classes=["section-note"],
                    )

            init_btn.click(
                fn=self.initialize_generator,
                inputs=[model_choice, device_choice, adapter_dir],
                outputs=init_status,
                concurrency_limit=1,
                concurrency_id="model-and-generation",
            )
            memory_btn.click(
                fn=self.get_memory_info,
                outputs=memory_info,
                concurrency_limit=1,
                concurrency_id="model-and-generation",
            )
            prompt.change(fn=self.inspect_prompts, inputs=[prompt, negative_prompt], outputs=prompt_token_info)
            negative_prompt.change(fn=self.inspect_prompts, inputs=[prompt, negative_prompt], outputs=prompt_token_info)
            negative_preset.change(
                fn=self.apply_negative_prompt_preset,
                inputs=[negative_preset, negative_prompt],
                outputs=negative_prompt,
            )
            apply_negative.click(
                fn=self.apply_negative_prompt_preset,
                inputs=[negative_preset, negative_prompt],
                outputs=negative_prompt,
            )
            aspect_ratio.change(
                fn=self.resolve_aspect_ratio,
                inputs=[aspect_ratio, width, height],
                outputs=[width, height],
            )
            scheduler.change(fn=self.show_scheduler_info, inputs=scheduler, outputs=scheduler_info)

            generate_event = generate_btn.click(
                fn=self.generate_image,
                inputs=[
                    prompt, negative_prompt, width, height, steps, guidance,
                    scheduler, seed, save_session_images, history_state,
                    lora_scale, session_id_state,
                ],
                outputs=[output_image, generation_info, saved_path, history_gallery, history_state],
                concurrency_limit=1,
                concurrency_id="model-and-generation",
            )
            history_ui_event = generate_event.then(
                fn=self.get_history_controls,
                inputs=[history_state, session_id_state],
                outputs=[latest_download, history_selector],
            )
            history_ui_event.then(
                fn=self.get_selected_download,
                inputs=[history_selector, history_state],
                outputs=selected_download,
            )

            regenerate_event = regenerate_btn.click(
                fn=self.regenerate_selected,
                inputs=[history_selector, history_state, session_id_state],
                outputs=[output_image, generation_info, saved_path, history_gallery, history_state],
                concurrency_limit=1,
                concurrency_id="model-and-generation",
            )
            regenerated_ui_event = regenerate_event.then(
                fn=self.get_history_controls,
                inputs=[history_state, session_id_state],
                outputs=[latest_download, history_selector],
            )
            regenerated_ui_event.then(
                fn=self.get_selected_download,
                inputs=[history_selector, history_state],
                outputs=selected_download,
            )

            history_selector.change(
                fn=self.get_selected_download,
                inputs=[history_selector, history_state],
                outputs=selected_download,
            )
            download_selected_btn.click(
                fn=self.get_selected_download,
                inputs=[history_selector, history_state],
                outputs=selected_download,
            )
            clear_event = clear_history_btn.click(
                fn=self.clear_history,
                inputs=history_state,
                outputs=[history_gallery, history_state],
            )
            clear_event.then(
                fn=self.get_history_controls,
                inputs=[history_state, session_id_state],
                outputs=[latest_download, history_selector],
            ).then(
                fn=lambda: None,
                inputs=None,
                outputs=selected_download,
            )
            export_history_btn.click(
                fn=self.export_session_history,
                inputs=session_id_state,
                outputs=[session_archive, history_status],
                concurrency_limit=1,
                concurrency_id="model-and-generation",
            )

        return interface


def main(argv: list[str] | None = None) -> None:
    """Start the app locally by default, with opt-in temporary sharing."""
    parser = argparse.ArgumentParser(
        description="Run the Stable Diffusion Gradio application."
    )
    parser.add_argument(
        "--config",
        default="configs/elevance_sd15_reference.yaml",
        help="YAML configuration to use (defaults to the verified SD 1.5 PNDM reference preset).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help=(
            "Create a temporary public Gradio link. The application still runs "
            "on this machine; this is not permanent hosting."
        ),
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    ui = StableDiffusionUI(base_config=config.inference)
    interface = ui.create_interface()
    interface.queue(max_size=2, default_concurrency_limit=1).launch(
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
        css=APP_CSS,
        share=args.share,
    )


if __name__ == "__main__":
    main()
