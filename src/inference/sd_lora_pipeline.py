from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image


class StableDiffusionLoRAGenerator:
    """Memory-conscious SD 1.5 generator, with an optional UNet LoRA adapter."""

    def __init__(
        self,
        *,
        pretrained_model_id: str,
        adapter_dir: str | Path | None = None,
        device: str = "auto",
        model_revision: str | None = None,
        adapter_weight_name: str = "pytorch_lora_weights.safetensors",
    ) -> None:
        try:
            from diffusers import StableDiffusionPipeline
        except ImportError as exc:
            raise RuntimeError("Install diffusers to use StableDiffusionLoRAGenerator") from exc

        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto"
            else device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if self.device.type not in {"cuda", "cpu"}:
            raise ValueError("device must be auto, cuda, or cpu")

        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.adapter_dir = Path(adapter_dir).expanduser().resolve() if adapter_dir else None
        if self.adapter_dir is not None and not self.adapter_dir.is_dir():
            raise FileNotFoundError(f"LoRA adapter directory not found: {self.adapter_dir}")

        load_kwargs = {"revision": model_revision} if model_revision else {}
        if self.dtype == torch.float16:
            load_kwargs["variant"] = "fp16"
        self.pipe = StableDiffusionPipeline.from_pretrained(
            pretrained_model_id,
            torch_dtype=self.dtype,
            use_safetensors=True,
            **load_kwargs,
        )
        if self.adapter_dir is not None:
            weight_path = self.adapter_dir / adapter_weight_name
            if not weight_path.is_file():
                raise FileNotFoundError(f"LoRA weights not found: {weight_path}")
            self.pipe.load_lora_weights(
                str(self.adapter_dir),
                weight_name=adapter_weight_name,
            )

        if self.device.type == "cuda":
            # Sequential offload minimizes peak live GPU memory on 4 GB cards.
            if hasattr(self.pipe, "enable_vae_slicing"):
                self.pipe.enable_vae_slicing()
            try:
                self.pipe.enable_sequential_cpu_offload()
            except Exception as exc:
                raise RuntimeError(
                    "CUDA offload requires Accelerate. Install requirements-sd-lora.txt."
                ) from exc
        else:
            self.pipe.to(self.device)

    @torch.inference_mode()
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
    ) -> tuple[Image.Image, dict[str, Any]]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if width <= 0 or height <= 0 or width % 8 or height % 8:
            raise ValueError("width and height must be positive multiples of 8")
        if steps <= 0:
            raise ValueError("steps must be positive")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        if not 0.0 <= lora_scale <= 2.0:
            raise ValueError("lora_scale must be between 0 and 2")

        generator = torch.Generator(device="cpu").manual_seed(seed)
        pipeline_kwargs = {
            "prompt": prompt.strip(),
            "negative_prompt": negative_prompt.strip() or None,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
        }
        if self.adapter_dir is not None:
            pipeline_kwargs["cross_attention_kwargs"] = {"scale": lora_scale}
        result = self.pipe(**pipeline_kwargs)
        if not result.images:
            raise RuntimeError("Stable Diffusion returned no images")
        metadata = {
            "prompt": prompt.strip(),
            "negative_prompt": negative_prompt.strip(),
            "width": width,
            "height": height,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "lora_scale": lora_scale,
            "adapter_dir": str(self.adapter_dir) if self.adapter_dir else None,
            "device": str(self.device),
            "dtype": str(self.dtype),
        }
        return result.images[0], metadata
