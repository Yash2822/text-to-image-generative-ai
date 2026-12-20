from __future__ import annotations

import csv
import dataclasses
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def _require_lora_dependencies():
    try:
        from diffusers import DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft import LoraConfig
        from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    except ImportError as exc:
        raise RuntimeError(
            "LoRA training dependencies are missing. Run: pip install -r requirements-sd-lora.txt"
        ) from exc
    return (
        DDPMScheduler,
        StableDiffusionPipeline,
        UNet2DConditionModel,
        convert_state_dict_to_diffusers,
        LoraConfig,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )




def _build_checkpoint_config(config, cache_payload: dict[str, Any]) -> dict[str, Any]:
    """Capture every training setting that affects a resumable run."""
    metadata = dataclasses.asdict(config)
    cache_metadata = cache_payload.get("metadata", {})
    metadata["dataset_fingerprint"] = cache_metadata.get("dataset_fingerprint")
    metadata["cache_sample_count"] = int(cache_payload["latents"].shape[0])
    return metadata


def _optimizer_step_succeeded(
    *, use_fp16: bool, scale_before: float, scale_after: float
) -> bool:
    """Detect GradScaler overflow skips without advancing optimizer-step state."""
    return not use_fp16 or scale_after >= scale_before


def _validate_resume_checkpoint(
    checkpoint: dict[str, Any], expected_config: dict[str, Any]
) -> None:
    if checkpoint.get("checkpoint_version") != 3:
        raise ValueError(
            "Unsupported checkpoint version. Start a new run with this LoRA implementation."
        )
    stored_config = checkpoint.get("config", {})
    mismatches = [
        key for key, expected in expected_config.items()
        if stored_config.get(key) != expected
    ]
    if mismatches:
        details = ", ".join(
            f"{key}: saved={stored_config.get(key)!r}, current={expected_config[key]!r}"
            for key in mismatches
        )
        raise ValueError(f"Cannot resume with changed experiment settings: {details}")


def _make_lr_lambda(warmup_steps: int, total_steps: int):
    warmup_steps = max(0, int(warmup_steps))
    total_steps = max(1, int(total_steps))

    def schedule(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return schedule


def _export_lora_adapter(unet, output_dir: Path) -> None:
    (
        _,
        StableDiffusionPipeline,
        _,
        convert_state_dict_to_diffusers,
        _,
        get_peft_model_state_dict,
        _,
    ) = _require_lora_dependencies()
    output_dir.mkdir(parents=True, exist_ok=True)
    state_dict = get_peft_model_state_dict(unet)
    state_dict = convert_state_dict_to_diffusers(state_dict)
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(output_dir),
        unet_lora_layers=state_dict,
        safe_serialization=True,
    )


def train_sd_lora(
    *,
    config,
    cache_payload: dict[str, Any],
    output_dir: str | Path,
    device: torch.device,
    resume: bool = False,
) -> dict[str, Any]:
    (
        DDPMScheduler,
        StableDiffusionPipeline,
        UNet2DConditionModel,
        _,
        LoraConfig,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    ) = _require_lora_dependencies()

    if hasattr(config, "validate"):
        config.validate()

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "checkpoint_latest.pt"
    metrics_path = output_dir / "metrics.csv"
    if state_path.exists() and not resume:
        raise FileExistsError(
            f"Run checkpoint already exists at {state_path}. Use --resume or choose a new --run-name."
        )

    use_fp16 = device.type == "cuda" and config.mixed_precision == "fp16"
    model_dtype = torch.float16 if use_fp16 else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)

    load_kwargs = {"revision": config.model_revision} if config.model_revision else {}
    scheduler = DDPMScheduler.from_pretrained(
        config.pretrained_model_id, subfolder="scheduler", **load_kwargs
    )
    unet_load_kwargs = {
        **load_kwargs,
        **({"variant": "fp16"} if use_fp16 else {}),
    }
    unet = UNet2DConditionModel.from_pretrained(
        config.pretrained_model_id,
        subfolder="unet",
        torch_dtype=model_dtype,
        use_safetensors=True,
        **unet_load_kwargs,
    ).to(device)
    unet.requires_grad_(False)

    if config.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    if config.use_xformers_if_available and device.type == "cuda":
        try:
            unet.enable_xformers_memory_efficient_attention()
            print("Attention backend: xFormers")
        except Exception:
            print("Attention backend: PyTorch SDPA/default processor")

    lora_config = LoraConfig(
        r=config.rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_config)
    trainable_parameters = [parameter for parameter in unet.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("No trainable LoRA parameters were created")
    for parameter in trainable_parameters:
        parameter.data = parameter.data.float()

    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    total_count = sum(parameter.numel() for parameter in unet.parameters())
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=_make_lr_lambda(config.lr_warmup_steps, config.max_train_steps),
    )

    latents = cache_payload["latents"]
    prompt_embeds = cache_payload["prompt_embeds"]
    if not isinstance(latents, torch.Tensor) or latents.ndim != 4:
        raise ValueError("cache_payload['latents'] must be a 4D tensor")
    if not isinstance(prompt_embeds, torch.Tensor) or prompt_embeds.ndim != 3:
        raise ValueError("cache_payload['prompt_embeds'] must be a 3D tensor")
    if latents.device.type != "cpu" or prompt_embeds.device.type != "cpu":
        raise ValueError("Cached latents and prompt embeddings must be CPU-resident")
    sample_count = latents.shape[0]
    expected_spatial = config.resolution // 8
    if tuple(latents.shape[1:]) != (4, expected_spatial, expected_spatial):
        raise ValueError(
            f"Cached latent shape {tuple(latents.shape[1:])} does not match "
            f"resolution={config.resolution}"
        )
    if prompt_embeds.shape[0] != sample_count:
        raise ValueError("Cached latent and prompt embedding row counts do not match")
    if sample_count < config.batch_size:
        raise ValueError(
            f"Cached dataset has {sample_count} samples, smaller than batch_size={config.batch_size}"
        )
    cache_metadata = cache_payload.get("metadata", {})
    if (
        cache_metadata.get("model_id") != config.pretrained_model_id
        or cache_metadata.get("model_revision") != config.model_revision
        or cache_metadata.get("resolution") != config.resolution
    ):
        raise ValueError("Cache model/revision/resolution does not match the training config")
    if not torch.isfinite(latents).all() or not torch.isfinite(prompt_embeds).all():
        raise ValueError("Cache contains non-finite tensors")
    expected_cross_attention_dim = int(unet.config.cross_attention_dim)
    if prompt_embeds.shape[-1] != expected_cross_attention_dim:
        raise ValueError(
            "Cached text embedding width does not match the loaded UNet: "
            f"cache={prompt_embeds.shape[-1]}, UNet={expected_cross_attention_dim}"
        )
    expected_resume_config = _build_checkpoint_config(config, cache_payload)

    sample_rng = torch.Generator(device="cpu").manual_seed(config.seed)
    global_step = 0
    accumulation_count = 0
    optimizer.zero_grad(set_to_none=True)

    if resume:
        if not state_path.is_file():
            raise FileNotFoundError(f"No checkpoint to resume: {state_path}")
        checkpoint = torch.load(state_path, map_location="cpu", weights_only=False)
        _validate_resume_checkpoint(checkpoint, expected_resume_config)
        set_peft_model_state_dict(unet, checkpoint["lora_state_dict"], adapter_name="default")
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])
        if checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        sample_rng.set_state(checkpoint["sample_rng_state"])
        if checkpoint.get("torch_rng_state") is not None:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        if checkpoint.get("python_rng_state") is not None:
            random.setstate(checkpoint["python_rng_state"])
        global_step = int(checkpoint["global_step"])
        print(f"Resumed LoRA training at optimizer step {global_step}")

    config_metadata = expected_resume_config

    new_metrics_file = not metrics_path.exists() or not resume
    metrics_file = metrics_path.open("w" if new_metrics_file else "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(
        metrics_file,
        fieldnames=["step", "loss", "learning_rate", "grad_norm", "elapsed_seconds"],
    )
    if new_metrics_file:
        writer.writeheader()

    print("=== STABLE DIFFUSION 1.5 COCO LoRA TRAINING ===")
    print(f"Device: {device} | precision: {model_dtype}")
    print(f"Trainable LoRA parameters: {trainable_count:,} / {total_count:,} UNet parameters")
    print(f"Cached pairs: {sample_count} | latent shape: {tuple(latents.shape[1:])}")
    print(f"Text embedding shape: {tuple(prompt_embeds.shape[1:])}")
    print(f"Batch size: {config.batch_size} | accumulation: {config.gradient_accumulation_steps}")
    print(f"Target optimizer steps: {config.max_train_steps} | starting step: {global_step}")

    import time
    start_time = time.perf_counter()
    unet.train()
    prediction_type = scheduler.config.prediction_type

    try:
        while global_step < config.max_train_steps:
            indices = torch.randint(
                low=0,
                high=sample_count,
                size=(config.batch_size,),
                generator=sample_rng,
                device="cpu",
            )
            batch_latents = latents.index_select(0, indices).to(
                device=device, dtype=model_dtype, non_blocking=True
            )
            batch_prompt_embeds = prompt_embeds.index_select(0, indices).to(
                device=device, dtype=model_dtype, non_blocking=True
            )

            noise = torch.randn_like(batch_latents)
            timesteps = torch.randint(
                0,
                scheduler.config.num_train_timesteps,
                (batch_latents.shape[0],),
                device=device,
                dtype=torch.long,
            )
            noisy_latents = scheduler.add_noise(batch_latents, noise, timesteps)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_fp16,
            ):
                model_prediction = unet(
                    noisy_latents,
                    timesteps,
                    batch_prompt_embeds,
                    return_dict=True,
                ).sample

            if prediction_type == "epsilon":
                target = noise
            elif prediction_type == "v_prediction":
                target = scheduler.get_velocity(batch_latents, noise, timesteps)
            else:
                raise ValueError(f"Unsupported scheduler prediction type: {prediction_type!r}")

            loss = F.mse_loss(model_prediction.float(), target.float())
            scaled_loss = loss / config.gradient_accumulation_steps
            scaler.scale(scaled_loss).backward()
            accumulation_count += 1

            if accumulation_count >= config.gradient_accumulation_steps:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable_parameters, config.max_grad_norm
                )
                # Capture the rate used for this optimizer update before the
                # scheduler advances to the next step.
                learning_rate_used = float(optimizer.param_groups[0]["lr"])
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale()
                optimizer.zero_grad(set_to_none=True)
                accumulation_count = 0

                # GradScaler skips optimizer.step() when FP16 gradients overflow.
                # Do not advance the LR schedule or completed-step counter then.
                optimizer_step_succeeded = _optimizer_step_succeeded(
                    use_fp16=use_fp16,
                    scale_before=scale_before,
                    scale_after=scale_after,
                )
                if not optimizer_step_succeeded:
                    print(
                        f"FP16 gradient overflow at optimizer step {global_step + 1}; "
                        f"skipped update and reduced loss scale to {scale_after:g}."
                    )
                    continue

                lr_scheduler.step()
                global_step += 1

                elapsed = time.perf_counter() - start_time
                row = {
                    "step": global_step,
                    "loss": float(loss.detach().cpu()),
                    "learning_rate": learning_rate_used,
                    "grad_norm": float(torch.as_tensor(grad_norm).detach().cpu()),
                    "elapsed_seconds": round(elapsed, 3),
                }
                writer.writerow(row)

                if global_step % 50 == 0 or global_step == 1:
                    metrics_file.flush()
                    print(
                        f"Step {global_step:06d}/{config.max_train_steps:06d} | "
                        f"loss={row['loss']:.5f} | lr={row['learning_rate']:.2e} | "
                        f"grad_norm={row['grad_norm']:.3f}"
                    )

                if global_step % config.save_every_steps == 0 or global_step == config.max_train_steps:
                    _save_checkpoint(
                        state_path=state_path,
                        unet=unet,
                        optimizer=optimizer,
                        lr_scheduler=lr_scheduler,
                        scaler=scaler,
                        sample_rng=sample_rng,
                        global_step=global_step,
                        config_metadata=config_metadata,
                    )
                    _export_lora_adapter(unet, adapter_dir)
                    print(f"Saved checkpoint and inference adapter at step {global_step}")

        if accumulation_count:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_parameters, config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            lr_scheduler.step()
            global_step += 1
            _save_checkpoint(
                state_path=state_path,
                unet=unet,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                scaler=scaler,
                sample_rng=sample_rng,
                global_step=global_step,
                config_metadata=config_metadata,
            )
            _export_lora_adapter(unet, adapter_dir)

    except KeyboardInterrupt:
        print("Training interrupted. Saving the latest completed optimizer step...")
        optimizer.zero_grad(set_to_none=True)
        _save_checkpoint(
            state_path=state_path,
            unet=unet,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            scaler=scaler,
            sample_rng=sample_rng,
            global_step=global_step,
            config_metadata=config_metadata,
        )
        _export_lora_adapter(unet, adapter_dir)
        raise
    except torch.cuda.OutOfMemoryError as exc:
        optimizer.zero_grad(set_to_none=True)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        _save_checkpoint(
            state_path=state_path,
            unet=unet,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            scaler=scaler,
            sample_rng=sample_rng,
            global_step=global_step,
            config_metadata=config_metadata,
        )
        _export_lora_adapter(unet, adapter_dir)
        raise RuntimeError(
            "CUDA out of memory. The latest completed-step checkpoint was saved. "
            "Resume with the same resolution/rank settings. If reducing resolution or rank, "
            "start a new run name because the LoRA parameter shapes will differ."
        ) from exc
    finally:
        metrics_file.flush()
        metrics_file.close()

    _save_checkpoint(
        state_path=state_path,
        unet=unet,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        scaler=scaler,
        sample_rng=sample_rng,
        global_step=global_step,
        config_metadata=config_metadata,
    )
    _export_lora_adapter(unet, adapter_dir)

    peak_memory_mib = None
    if device.type == "cuda":
        peak_memory_mib = round(torch.cuda.max_memory_allocated(device) / 1024**2, 1)

    summary = {
        "experiment_name": config.experiment_name,
        "model_id": config.pretrained_model_id,
        "global_step": global_step,
        "trainable_lora_parameters": trainable_count,
        "dataset_samples": sample_count,
        "resolution": config.resolution,
        "device": str(device),
        "peak_cuda_memory_mib": peak_memory_mib,
        "adapter_dir": str(adapter_dir),
        "checkpoint": str(state_path),
        "elapsed_seconds": round(time.perf_counter() - start_time, 2),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del unet
    gc_collect = __import__("gc")
    gc_collect.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(json.dumps(summary, indent=2))
    return summary


def _save_checkpoint(
    *,
    state_path: Path,
    unet,
    optimizer,
    lr_scheduler,
    scaler,
    sample_rng: torch.Generator,
    global_step: int,
    config_metadata: dict[str, Any],
) -> None:
    _, _, _, _, _, get_peft_model_state_dict, _ = _require_lora_dependencies()
    temporary = state_path.with_suffix(state_path.suffix + ".tmp")
    def to_cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {key: to_cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [to_cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(to_cpu(item) for item in value)
        return value

    checkpoint = {
        "checkpoint_version": 3,
        "global_step": global_step,
        "config": config_metadata,
        "lora_state_dict": to_cpu(get_peft_model_state_dict(unet)),
        "optimizer_state_dict": to_cpu(optimizer.state_dict()),
        "lr_scheduler_state_dict": lr_scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "sample_rng_state": sample_rng.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_rng_state": random.getstate(),
    }
    torch.save(checkpoint, temporary)
    temporary.replace(state_path)
