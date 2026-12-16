from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Any

import torch

CACHE_VERSION = 2


def cache_metadata_matches(
    metadata: dict[str, Any],
    *,
    model_id: str,
    model_revision: str | None,
    resolution: int,
    dataset_fingerprint: str,
    sample_count: int,
) -> bool:
    return (
        metadata.get("cache_version") == CACHE_VERSION
        and metadata.get("model_id") == model_id
        and metadata.get("model_revision") == model_revision
        and metadata.get("resolution") == resolution
        and metadata.get("dataset_fingerprint") == dataset_fingerprint
        and metadata.get("sample_count") == sample_count
    )


def _device_dtype(device: torch.device, mixed_precision: str) -> torch.dtype:
    if device.type == "cuda" and mixed_precision == "fp16":
        return torch.float16
    return torch.float32


def _from_pretrained_kwargs(model_revision: str | None) -> dict[str, Any]:
    return {"revision": model_revision} if model_revision else {}


def prepare_sd_lora_cache(
    dataset,
    *,
    model_id: str,
    model_revision: str | None = None,
    resolution: int,
    cache_path: str | Path,
    device: torch.device,
    cache_batch_size: int = 1,
    mixed_precision: str = "fp16",
) -> Path:
    """Precompute frozen VAE latents and text embeddings, stored on CPU/disk.

    The VAE and text encoder are loaded in separate passes, so they never occupy
    GPU memory at the same time. The UNet is loaded only after this cache exists.
    """
    from torch.utils.data import DataLoader

    if cache_batch_size <= 0:
        raise ValueError("cache_batch_size must be positive")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.is_file():
        try:
            existing = load_sd_lora_cache(cache_path)
            if cache_metadata_matches(
                existing.get("metadata", {}),
                model_id=model_id,
                model_revision=model_revision,
                resolution=resolution,
                dataset_fingerprint=dataset.fingerprint,
                sample_count=len(dataset),
            ):
                latents = existing["latents"]
                prompt_embeds = existing["prompt_embeds"]
                expected_latent_shape = (
                    len(dataset), 4, resolution // 8, resolution // 8
                )
                if (
                    tuple(latents.shape) == expected_latent_shape
                    and prompt_embeds.shape[0] == len(dataset)
                    and prompt_embeds.ndim == 3
                ):
                    print(f"Reusing compatible latent/text cache: {cache_path}")
                    return cache_path
        except Exception as exc:
            print(f"Existing cache is unreadable or invalid and will be rebuilt: {exc}")
        print("Existing cache metadata or tensor shapes do not match this experiment. Rebuilding it.")

    try:
        from diffusers import AutoencoderKL
        from transformers import CLIPTextModel, CLIPTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Stable Diffusion LoRA dependencies are missing. Install the project LoRA requirements."
        ) from exc

    dtype = _device_dtype(device, mixed_precision)
    count = len(dataset)
    latent_h = resolution // 8
    latent_w = resolution // 8
    latents_cpu = torch.empty((count, 4, latent_h, latent_w), dtype=torch.float16, device="cpu")

    loader = DataLoader(
        dataset,
        batch_size=cache_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # Make VAE posterior sampling reproducible for a fixed dataset/config seed.
    torch.manual_seed(int(getattr(dataset, "seed", 42)))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(getattr(dataset, "seed", 42)))

    load_kwargs = _from_pretrained_kwargs(model_revision)
    component_load_kwargs = {
        **load_kwargs,
        **({"variant": "fp16"} if dtype == torch.float16 else {}),
    }
    print("Preparing COCO VAE latents...")
    vae = AutoencoderKL.from_pretrained(
        model_id,
        subfolder="vae",
        torch_dtype=dtype,
        use_safetensors=True,
        **component_load_kwargs,
    ).to(device)
    vae.eval().requires_grad_(False)
    scaling_factor = float(getattr(vae.config, "scaling_factor", 0.18215))

    offset = 0
    with torch.inference_mode():
        for batch in loader:
            pixels = batch["pixel_values"].to(device=device, dtype=dtype, non_blocking=True)
            encoded = vae.encode(pixels).latent_dist.sample() * scaling_factor
            encoded = encoded.to(device="cpu", dtype=torch.float16)
            size = encoded.shape[0]
            latents_cpu[offset:offset + size].copy_(encoded)
            offset += size
            if offset % max(cache_batch_size * 100, 1) == 0 or offset == count:
                print(f"  VAE cache: {offset}/{count}")

    del vae
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Preparing Stable Diffusion text embeddings...")
    tokenizer = CLIPTokenizer.from_pretrained(
        model_id, subfolder="tokenizer", **load_kwargs
    )
    text_encoder = CLIPTextModel.from_pretrained(
        model_id,
        subfolder="text_encoder",
        torch_dtype=dtype,
        use_safetensors=True,
        **component_load_kwargs,
    ).to(device)
    text_encoder.eval().requires_grad_(False)

    max_length = int(tokenizer.model_max_length)
    hidden_size = int(text_encoder.config.hidden_size)
    prompt_embeds_cpu = torch.empty(
        (count, max_length, hidden_size), dtype=torch.float16, device="cpu"
    )
    captions = [sample["caption"] for sample in dataset.samples]

    with torch.inference_mode():
        for start in range(0, count, cache_batch_size):
            end = min(start + cache_batch_size, count)
            tokens = tokenizer(
                captions[start:end],
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = tokens.input_ids.to(device)
            embeds = text_encoder(input_ids, return_dict=True).last_hidden_state
            prompt_embeds_cpu[start:end].copy_(embeds.to(device="cpu", dtype=torch.float16))
            if end % max(cache_batch_size * 100, 1) == 0 or end == count:
                print(f"  Text cache: {end}/{count}")

    del text_encoder, tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    metadata = {
        "cache_version": CACHE_VERSION,
        "model_id": model_id,
        "model_revision": model_revision,
        "resolution": resolution,
        "dataset_fingerprint": dataset.fingerprint,
        "sample_count": count,
        "latent_shape": list(latents_cpu.shape[1:]),
        "prompt_embedding_shape": list(prompt_embeds_cpu.shape[1:]),
        "scaling_factor": scaling_factor,
        "dtype": "float16",
    }
    temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save(
        {
            "metadata": metadata,
            "latents": latents_cpu,
            "prompt_embeds": prompt_embeds_cpu,
            "captions": captions,
            "image_ids": [int(sample["image_id"]) for sample in dataset.samples],
        },
        temporary_path,
    )
    os.replace(temporary_path, cache_path)
    print(f"Saved cache: {cache_path}")
    print(f"Latents: {tuple(latents_cpu.shape)} | Text embeddings: {tuple(prompt_embeds_cpu.shape)}")
    return cache_path


def load_sd_lora_cache(cache_path: str | Path) -> dict[str, Any]:
    path = Path(cache_path)
    if not path.is_file():
        raise FileNotFoundError(f"LoRA cache not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("LoRA cache payload must be a mapping")
    if not isinstance(payload.get("metadata"), dict):
        raise ValueError("LoRA cache metadata must be a mapping")
    required = {"metadata", "latents", "prompt_embeds", "captions", "image_ids"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"LoRA cache is missing fields: {sorted(missing)}")
    latents = payload["latents"]
    prompt_embeds = payload["prompt_embeds"]
    if not isinstance(latents, torch.Tensor) or latents.ndim != 4:
        raise ValueError("Cached latents must be a 4D tensor")
    if not isinstance(prompt_embeds, torch.Tensor) or prompt_embeds.ndim != 3:
        raise ValueError("Cached prompt embeddings must be a 3D tensor")
    if latents.shape[0] != prompt_embeds.shape[0]:
        raise ValueError("Cached latent and prompt counts do not match")
    if latents.shape[0] != len(payload["captions"]) or latents.shape[0] != len(payload["image_ids"]):
        raise ValueError("Cached metadata row counts do not match tensors")
    if payload["metadata"].get("sample_count") != latents.shape[0]:
        raise ValueError("Cache metadata sample_count does not match cached tensors")
    if not torch.isfinite(latents).all() or not torch.isfinite(prompt_embeds).all():
        raise ValueError("Cache contains non-finite values")
    return payload
