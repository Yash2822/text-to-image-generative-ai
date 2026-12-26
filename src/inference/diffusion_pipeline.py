"""Memory-conscious Stable Diffusion inference wrapper.

Stable Diffusion's own tokenizer and text encoder handle prompt conditioning.
The project's separate CLIP text encoder remains an independent component.
CUDA execution uses sequential CPU offloading for low-VRAM devices.
"""
from __future__ import annotations
from uuid import uuid4
import gc
import math
import os
import time
from datetime import datetime
from typing import Optional

import torch
from PIL import Image
from diffusers import (
    StableDiffusionPipeline,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    DPMSolverMultistepScheduler,
    DDIMScheduler,
    LMSDiscreteScheduler,
    PNDMScheduler,
)

from src.utils.config import InferenceConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)

SCHEDULER_MAP = {
    "euler_a": EulerAncestralDiscreteScheduler,
    "euler": EulerDiscreteScheduler,
    "ddim": DDIMScheduler,
    "dpm_solver": DPMSolverMultistepScheduler,
    "lms": LMSDiscreteScheduler,
    "pndm": PNDMScheduler,
}

SCHEDULER_INFO = {
    "euler_a": ("Euler Ancestral", "Fast, good for creative images"),
    "euler": ("Euler", "Deterministic, consistent results"),
    "ddim": ("DDIM", "Classic scheduler"),
    "dpm_solver": ("DPM Solver", "High quality, efficient"),
    "lms": ("LMS", "Linear multistep scheduler"),
    "pndm": ("PNDM", "Stable Diffusion 1.5 reference scheduler"),
}

MAX_SEED = 2**32 - 1


def resolve_device(device: str) -> torch.device:
    """Resolve auto/cpu/cuda into a supported torch device."""
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string")

    requested = device.strip().lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        resolved = torch.device(requested)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid device: {device!r}") from exc

    if resolved.type not in {"cpu", "cuda"}:
        raise ValueError(
            f"Unsupported device type {resolved.type!r}; use 'auto', 'cpu', or 'cuda'"
        )

    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but PyTorch cannot access a CUDA device."
        )

    return resolved


class StableDiffusionGenerator:
    """Load a pretrained Stable Diffusion pipeline and generate images."""

    def __init__(self, config: InferenceConfig | None = None):
        self.config = config or InferenceConfig()
        self.device = resolve_device(self.config.device)
        self.dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.offload_strategy = "none"
        self.current_scheduler: str | None = None

        logger.info("Initializing Stable Diffusion on %s", self.device)
        logger.info("Using precision: %s", self.dtype)

        self.pipe = self._load_pipeline(self.config.pretrained_model_id)

        if not self.set_scheduler(self.config.default_scheduler):
            raise ValueError(
                f"Could not configure default scheduler "
                f"{self.config.default_scheduler!r}"
            )

        logger.info(
            "Stable Diffusion ready (offload strategy: %s)",
            self.offload_strategy,
        )

    def _load_pipeline(self, model_id: str) -> StableDiffusionPipeline:
        """Load weights and configure placement once.

        Safety checking is left enabled by Diffusers defaults. Sequential
        offloading is selected for CUDA because the target GPU has limited VRAM.
        """
        try:
            pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=self.dtype,
                use_safetensors=True,
            )

            if self.device.type == "cuda":
                pipe.enable_sequential_cpu_offload(
                    gpu_id=self.device.index or 0,
                    device=self.device.type,
                )
                self.offload_strategy = "sequential_cpu_offload"
                logger.info("Sequential CPU offloading enabled")
            else:
                pipe.to(self.device)
                self.offload_strategy = "none"
                logger.info("Pipeline loaded on CPU")

            # Enable VAE slicing through the VAE module directly.
            vae = getattr(pipe, "vae", None)
            enable_slicing = getattr(vae, "enable_slicing", None)

            if callable(enable_slicing):
                enable_slicing()

            return pipe
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Stable Diffusion model {model_id!r}: {exc}"
            ) from exc

    def set_scheduler(self, scheduler_name: str) -> bool:
        """Switch scheduler, preserving the existing scheduler on failure."""
        if scheduler_name not in SCHEDULER_MAP:
            logger.warning("Unknown scheduler: %s", scheduler_name)
            return False

        try:
            scheduler_class = SCHEDULER_MAP[scheduler_name]
            new_scheduler = scheduler_class.from_config(
                self.pipe.scheduler.config
            )
            self.pipe.scheduler = new_scheduler
            self.current_scheduler = scheduler_name
            display_name, description = SCHEDULER_INFO[scheduler_name]
            logger.info(
                "Scheduler changed: %s (%s)", display_name, description
            )
            return True
        except Exception as exc:
            logger.error("Could not apply scheduler %s: %s", scheduler_name, exc)
            return False

    @staticmethod
    def _validate_generation_inputs(
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int | None,
    ) -> None:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string")
        if not isinstance(negative_prompt, str):
            raise TypeError("negative_prompt must be a string")

        for name, value in (("width", width), ("height", height)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            if value % 8 != 0:
                raise ValueError(
                    f"{name} must be divisible by 8; received {value}. "
                    "Dimensions will not be silently changed."
                )

        if (
            isinstance(num_inference_steps, bool)
            or not isinstance(num_inference_steps, int)
        ):
            raise TypeError("num_inference_steps must be an integer")
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")

        if isinstance(guidance_scale, bool) or not isinstance(
            guidance_scale, (int, float)
        ):
            raise TypeError("guidance_scale must be a number")
        if not math.isfinite(float(guidance_scale)):
            raise ValueError("guidance_scale must be finite")
        if guidance_scale < 0:
            raise ValueError("guidance_scale cannot be negative")

        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("seed must be an integer or None")
            if not 0 <= seed <= MAX_SEED:
                raise ValueError(f"seed must be between 0 and {MAX_SEED}")

    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
        scheduler: str | None = None,
    ) -> tuple[Image.Image, dict]:
        """Generate one image and return it with reproducibility metadata."""
        self._validate_generation_inputs(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )

        requested_scheduler = scheduler or self.current_scheduler
        if not requested_scheduler:
            raise RuntimeError("No scheduler is configured")
        if not self.set_scheduler(requested_scheduler):
            raise ValueError(
                f"Unsupported or unusable scheduler: {requested_scheduler!r}"
            )

        resolved_seed = (
            int(torch.randint(0, MAX_SEED + 1, (1,)).item())
            if seed is None
            else seed
        )

        # Generate the random noise on CPU to minimize VRAM usage. Diffusers
        # transfers latent tensors to the pipeline execution device.
        generator = torch.Generator(device="cpu")
        generator.manual_seed(resolved_seed)

        generation_kwargs = {
            "prompt": prompt.strip(),
            "negative_prompt": negative_prompt.strip() or None,
            "width": width,
            "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": float(guidance_scale),
            "generator": generator,
        }

        logger.info(
            "Generating image: size=%dx%d, steps=%d, guidance=%.2f, "
            "seed=%d, scheduler=%s",
            width,
            height,
            num_inference_steps,
            guidance_scale,
            resolved_seed,
            self.current_scheduler,
        )

        start_time = time.perf_counter()
        try:
            with torch.inference_mode():
                result = self.pipe(**generation_kwargs)

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

            if not getattr(result, "images", None):
                raise RuntimeError(
                    "The diffusion pipeline returned no generated images."
                )

            generation_time = time.perf_counter() - start_time
            image = result.images[0]
            metadata = {
                "model_id": self.config.pretrained_model_id,
                "prompt": prompt.strip(),
                "negative_prompt": negative_prompt.strip(),
                "width": width,
                "height": height,
                "steps": num_inference_steps,
                "guidance_scale": float(guidance_scale),
                "scheduler": self.current_scheduler,
                "seed": resolved_seed,
                "generation_time": round(generation_time, 2),
                "device": str(self.device),
                "dtype": str(self.dtype),
                "offload_strategy": self.offload_strategy,
                "safety_checker_enabled": (
                    getattr(self.pipe, "safety_checker", None) is not None
                ),
            }
            logger.info("Generated image in %.2f seconds", generation_time)
            return image, metadata

        except torch.cuda.OutOfMemoryError as exc:
            self._cleanup_memory()
            raise RuntimeError(
                "CUDA ran out of memory during generation. Sequential CPU "
                "offloading is already enabled. Try a smaller resolution "
                "(for example 384x384), fewer inference steps, or close other "
                "GPU-intensive applications."
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Generation failed: {exc}") from exc

    def _cleanup_memory(self) -> None:
        """Release cached GPU memory after an out-of-memory failure."""
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def get_memory_usage(self) -> dict:
        if self.device.type == "cuda":
            return {
                "allocated_gb": (
                    torch.cuda.memory_allocated(self.device) / 1024**3
                ),
                "reserved_gb": (
                    torch.cuda.memory_reserved(self.device) / 1024**3
                ),
                "max_allocated_gb": (
                    torch.cuda.max_memory_allocated(self.device) / 1024**3
                ),
                "total_gb": (
                    torch.cuda.get_device_properties(
                        self.device
                    ).total_memory / 1024**3
                ),
            }
        return {
            "device": "cpu",
            "note": "CUDA memory tracking is not available in CPU mode",
        }

    def save_image(
        self,
        image: Image.Image,
        metadata: dict,
        output_dir: str | None = None,
    ) -> str:
        """Save an image and metadata using a collision-safe unique filename."""
        output_dir = output_dir or self.config.output_dir
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        # Reserve a unique path atomically. This avoids collisions even when
        # consecutive calls receive identical timestamps on Windows.
        while True:
            unique_id = uuid4().hex
            filename = (
                f"sd_gen_{timestamp}_{unique_id}_"
                f"s{metadata['seed']}_"
                f"{metadata['width']}x{metadata['height']}.png"
            )
            filepath = os.path.join(output_dir, filename)

            try:
                with open(filepath, "xb"):
                    pass
                break
            except FileExistsError:
                continue

        try:
            image.save(filepath, format="PNG")
        except Exception:
            try:
                os.remove(filepath)
            except FileNotFoundError:
                pass
            raise

        metadata_file = os.path.splitext(filepath)[0] + "_metadata.txt"

        with open(metadata_file, "w", encoding="utf-8") as file:
            file.write("Stable Diffusion Generation Metadata\n")
            file.write("=" * 40 + "\n")
            for key, value in metadata.items():
                file.write(f"{key}: {value}\n")

        logger.info("Saved generated image: %s", filepath)
        return filepath
