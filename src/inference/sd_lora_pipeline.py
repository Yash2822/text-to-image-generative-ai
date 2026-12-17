"""Memory-conscious Stable Diffusion 1.5 inference with an optional UNet LoRA.

The public methods intentionally mirror StableDiffusionGenerator so the
Gradio application can switch backends without duplicating generation logic.
"""
from __future__ import annotations

import gc
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.inference.diffusion_pipeline import (
    MAX_SEED,
    SCHEDULER_MAP,
    StableDiffusionGenerator,
    resolve_device,
)


class StableDiffusionLoRAGenerator:
    """Load SD 1.5 and optionally attach a trained UNet attention LoRA adapter."""

    def __init__(
        self,
        *,
        pretrained_model_id: str,
        adapter_dir: str | Path | None = None,
        device: str = "auto",
        model_revision: str | None = None,
        adapter_weight_name: str = "pytorch_lora_weights.safetensors",
        default_scheduler: str = "euler_a",
        output_dir: str | Path = "outputs",
    ) -> None:
        try:
            from diffusers import StableDiffusionPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Install diffusers to use StableDiffusionLoRAGenerator."
            ) from exc

        if not isinstance(pretrained_model_id, str) or not pretrained_model_id.strip():
            raise ValueError("pretrained_model_id must be a non-empty string")

        self.pretrained_model_id = pretrained_model_id.strip()
        self.model_revision = model_revision
        self.device = resolve_device(device)
        self.dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.offload_strategy = "none"
        self.current_scheduler: str | None = None
        self.output_dir = Path(output_dir).expanduser()
        self.adapter_weight_name = adapter_weight_name
        self.adapter_dir = (
            Path(os.path.expandvars(str(adapter_dir))).expanduser().resolve()
            if adapter_dir is not None and str(adapter_dir).strip()
            else None
        )

        if self.adapter_dir is not None:
            if not self.adapter_dir.is_dir():
                raise FileNotFoundError(
                    f"LoRA adapter directory not found: {self.adapter_dir}"
                )
            weight_path = self.adapter_dir / self.adapter_weight_name
            if not weight_path.is_file():
                raise FileNotFoundError(
                    f"LoRA adapter weights not found: {weight_path}"
                )

        load_kwargs: dict[str, Any] = {"use_safetensors": True}
        if self.model_revision:
            load_kwargs["revision"] = self.model_revision
        if self.dtype == torch.float16:
            load_kwargs["variant"] = "fp16"

        try:
            self.pipe = StableDiffusionPipeline.from_pretrained(
                self.pretrained_model_id,
                torch_dtype=self.dtype,
                **load_kwargs,
            )

            if self.adapter_dir is not None:
                try:
                    self.pipe.load_lora_weights(
                        str(self.adapter_dir),
                        weight_name=self.adapter_weight_name,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        "Failed to load the selected COCO LoRA adapter from "
                        f"{self.adapter_dir}: {exc}"
                    ) from exc

            # Enable VAE slicing through the VAE component API. The pipeline-
            # level enable_vae_slicing alias is deprecated in newer Diffusers.
            vae = getattr(self.pipe, "vae", None)
            enable_slicing = getattr(vae, "enable_slicing", None)
            if callable(enable_slicing):
                enable_slicing()

            if self.device.type == "cuda":
                self.pipe.enable_sequential_cpu_offload(
                    gpu_id=self.device.index or 0,
                    device=self.device.type,
                )
                self.offload_strategy = "sequential_cpu_offload"
            else:
                self.pipe.to(self.device)
                self.offload_strategy = "none"

            if not self.set_scheduler(default_scheduler):
                raise ValueError(
                    f"Could not configure default scheduler {default_scheduler!r}"
                )
        except Exception:
            # Do not leave a partially initialized pipeline referenced on the
            # generator when model or adapter setup fails.
            pipe = getattr(self, "pipe", None)
            if pipe is not None:
                del self.pipe
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise

    def set_scheduler(self, scheduler_name: str) -> bool:
        """Switch scheduler while preserving the current one on failure."""
        if scheduler_name not in SCHEDULER_MAP:
            return False
        try:
            scheduler_class = SCHEDULER_MAP[scheduler_name]
            new_scheduler = scheduler_class.from_config(self.pipe.scheduler.config)
            self.pipe.scheduler = new_scheduler
            self.current_scheduler = scheduler_name
            return True
        except Exception:
            return False

    @staticmethod
    def _validate_lora_scale(lora_scale: float) -> float:
        if isinstance(lora_scale, bool) or not isinstance(lora_scale, (int, float)):
            raise TypeError("lora_scale must be a number")
        value = float(lora_scale)
        if not math.isfinite(value) or not 0.0 <= value <= 2.0:
            raise ValueError("lora_scale must be finite and between 0 and 2")
        return value

    @torch.inference_mode()
    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        seed: int | None = None,
        scheduler: str | None = None,
        lora_scale: float = 1.0,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Generate one image using the shared base/LoRA inference contract."""
        StableDiffusionGenerator._validate_generation_inputs(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        scale = self._validate_lora_scale(lora_scale)

        requested_scheduler = scheduler or self.current_scheduler
        if not requested_scheduler or not self.set_scheduler(requested_scheduler):
            raise ValueError(
                f"Unsupported or unusable scheduler: {requested_scheduler!r}"
            )

        resolved_seed = (
            int(torch.randint(0, MAX_SEED + 1, (1,)).item())
            if seed is None
            else seed
        )
        generator = torch.Generator(device="cpu").manual_seed(resolved_seed)
        pipeline_kwargs: dict[str, Any] = {
            "prompt": prompt.strip(),
            "negative_prompt": negative_prompt.strip() or None,
            "width": width,
            "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": float(guidance_scale),
            "generator": generator,
        }
        if self.adapter_dir is not None:
            # Diffusers supports this scale path for Stable Diffusion UNet
            # attention LoRAs. A scale of 0 uses the base weights only.
            pipeline_kwargs["cross_attention_kwargs"] = {"scale": scale}

        start_time = time.perf_counter()
        try:
            result = self.pipe(**pipeline_kwargs)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            if not getattr(result, "images", None):
                raise RuntimeError("Stable Diffusion returned no images")

            image = result.images[0]
            metadata: dict[str, Any] = {
                "backend": "sd15_coco_lora" if self.adapter_dir else "sd15_base",
                "model_id": self.pretrained_model_id,
                "model_revision": self.model_revision,
                "prompt": prompt.strip(),
                "negative_prompt": negative_prompt.strip(),
                "width": width,
                "height": height,
                "steps": num_inference_steps,
                "guidance_scale": float(guidance_scale),
                "scheduler": self.current_scheduler,
                "seed": resolved_seed,
                "generation_time": round(time.perf_counter() - start_time, 2),
                "device": str(self.device),
                "dtype": str(self.dtype),
                "offload_strategy": self.offload_strategy,
                "adapter_dir": str(self.adapter_dir) if self.adapter_dir else None,
                "adapter_weight_name": (
                    self.adapter_weight_name if self.adapter_dir else None
                ),
                "lora_scale": scale if self.adapter_dir else None,
                "safety_checker_enabled": (
                    getattr(self.pipe, "safety_checker", None) is not None
                ),
            }
            return image, metadata
        except torch.cuda.OutOfMemoryError as exc:
            self._cleanup_memory()
            raise RuntimeError(
                "CUDA ran out of memory during image generation. Sequential "
                "CPU offloading is enabled. Try 384x384 or close other GPU apps."
            ) from exc
        except Exception as exc:
            if isinstance(exc, RuntimeError) and str(exc).startswith("CUDA ran out"):
                raise
            raise RuntimeError(f"Generation failed: {exc}") from exc

    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 25,
        guidance_scale: float = 7.5,
        seed: int = 42,
        lora_scale: float = 1.0,
        scheduler: str | None = None,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Backward-compatible shorthand used by the Task 5 CLI/evaluator."""
        return self.generate_image(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            scheduler=scheduler,
            lora_scale=lora_scale,
        )

    def get_memory_usage(self) -> dict[str, float | str]:
        if self.device.type == "cuda":
            return {
                "allocated_gb": torch.cuda.memory_allocated(self.device) / 1024**3,
                "reserved_gb": torch.cuda.memory_reserved(self.device) / 1024**3,
                "max_allocated_gb": torch.cuda.max_memory_allocated(self.device) / 1024**3,
                "total_gb": (
                    torch.cuda.get_device_properties(self.device).total_memory
                    / 1024**3
                ),
            }
        return {
            "device": "cpu",
            "note": "CUDA memory tracking is not available in CPU mode",
        }

    def save_image(
        self,
        image: Image.Image,
        metadata: dict[str, Any],
        output_dir: str | Path | None = None,
    ) -> str:
        destination = Path(output_dir) if output_dir is not None else self.output_dir
        destination.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = (
            f"sd_gen_{timestamp}_s{metadata['seed']}_"
            f"{metadata['width']}x{metadata['height']}.png"
        )
        image_path = destination / filename
        image.save(image_path, format="PNG")
        metadata_path = image_path.with_name(f"{image_path.stem}_metadata.txt")
        metadata_path.write_text(
            "Stable Diffusion Generation Metadata\n"
            + "=" * 40
            + "\n"
            + "".join(f"{key}: {value}\n" for key, value in metadata.items()),
            encoding="utf-8",
        )
        return str(image_path)

    def _cleanup_memory(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
