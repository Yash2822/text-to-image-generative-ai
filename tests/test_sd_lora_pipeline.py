from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import diffusers
import pytest
import torch
from PIL import Image

from src.inference import sd_lora_pipeline as lp


class FakeScheduler:
    def __init__(self, config=None):
        self.config = config or {"fake": True}

    @classmethod
    def from_config(cls, config):
        return cls(config)


class FakeVAE:
    def __init__(self):
        self.slicing_enabled = False

    def enable_slicing(self):
        self.slicing_enabled = True


class FakePipe:
    def __init__(self):
        self.scheduler = FakeScheduler()
        self.vae = FakeVAE()
        self.safety_checker = object()
        self.to_calls = []
        self.offload_calls = []
        self.lora_load_calls = []
        self.last_call_kwargs = None
        self.fail_lora_load = False

    def load_lora_weights(self, directory, weight_name):
        self.lora_load_calls.append((directory, weight_name))
        if self.fail_lora_load:
            raise RuntimeError("adapter tensor mismatch")

    def enable_sequential_cpu_offload(self, **kwargs):
        self.offload_calls.append(kwargs)

    def to(self, device):
        self.to_calls.append(device)
        return self

    def __call__(self, **kwargs):
        self.last_call_kwargs = kwargs
        return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]))])


@pytest.fixture
def fake_diffusers(monkeypatch):
    state = {"kwargs": None, "pipes": []}

    def fake_from_pretrained(cls, model_id, **kwargs):
        state["kwargs"] = (model_id, kwargs)
        pipe = FakePipe()
        state["pipes"].append(pipe)
        return pipe

    monkeypatch.setattr(
        diffusers.StableDiffusionPipeline,
        "from_pretrained",
        classmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(
        lp,
        "SCHEDULER_MAP",
        {name: FakeScheduler for name in lp.SCHEDULER_MAP},
    )
    return state


def make_adapter(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "pytorch_lora_weights.safetensors").write_bytes(b"weights")
    return adapter


def test_adapter_loads_with_safetensors_and_vae_slicing(fake_diffusers, tmp_path):
    adapter = make_adapter(tmp_path)
    generator = lp.StableDiffusionLoRAGenerator(
        pretrained_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        adapter_dir=adapter,
        device="cpu",
    )

    model_id, load_kwargs = fake_diffusers["kwargs"]
    pipe = fake_diffusers["pipes"][-1]
    assert model_id == "stable-diffusion-v1-5/stable-diffusion-v1-5"
    assert load_kwargs["use_safetensors"] is True
    assert "variant" not in load_kwargs  # CPU uses full precision weights.
    assert pipe.lora_load_calls == [
        (str(adapter.resolve()), "pytorch_lora_weights.safetensors")
    ]
    assert pipe.vae.slicing_enabled is True
    assert pipe.to_calls == [torch.device("cpu")]
    assert generator.current_scheduler == "euler_a"


def test_lora_initialization_tolerates_pipeline_without_vae(monkeypatch, tmp_path):
    adapter = make_adapter(tmp_path)

    def fake_from_pretrained(cls, model_id, **kwargs):
        pipe = FakePipe()
        del pipe.vae
        return pipe

    monkeypatch.setattr(
        diffusers.StableDiffusionPipeline,
        "from_pretrained",
        classmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(
        lp,
        "SCHEDULER_MAP",
        {name: FakeScheduler for name in lp.SCHEDULER_MAP},
    )

    generator = lp.StableDiffusionLoRAGenerator(
        pretrained_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        adapter_dir=adapter,
        device="cpu",
    )

    assert generator.device.type == "cpu"
    assert generator.offload_strategy == "none"
    assert generator.current_scheduler == "euler_a"


def test_lora_generation_uses_scale_and_returns_reproducibility_metadata(
    fake_diffusers, tmp_path
):
    adapter = make_adapter(tmp_path)
    generator = lp.StableDiffusionLoRAGenerator(
        pretrained_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        adapter_dir=adapter,
        device="cpu",
    )

    image, metadata = generator.generate_image(
        prompt="a black motorcycle",
        width=512,
        height=512,
        num_inference_steps=25,
        guidance_scale=7.5,
        seed=42,
        scheduler="ddim",
        lora_scale=1.4,
    )

    pipe = fake_diffusers["pipes"][-1]
    assert image.size == (512, 512)
    assert pipe.last_call_kwargs["cross_attention_kwargs"] == {"scale": 1.4}
    assert pipe.last_call_kwargs["generator"].initial_seed() == 42
    assert metadata["backend"] == "sd15_coco_lora"
    assert metadata["lora_scale"] == 1.4
    assert metadata["scheduler"] == "ddim"
    assert metadata["seed"] == 42
    assert metadata["safety_checker_enabled"] is True


def test_base_mode_does_not_pass_lora_scale(fake_diffusers):
    generator = lp.StableDiffusionLoRAGenerator(
        pretrained_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        adapter_dir=None,
        device="cpu",
    )
    _, metadata = generator.generate_image("a red car", seed=123)

    kwargs = fake_diffusers["pipes"][-1].last_call_kwargs
    assert "cross_attention_kwargs" not in kwargs
    assert metadata["backend"] == "sd15_base"
    assert metadata["adapter_dir"] is None
    assert metadata["lora_scale"] is None


def test_missing_adapter_weights_fail_before_model_loading(fake_diffusers, tmp_path):
    empty_adapter = tmp_path / "empty"
    empty_adapter.mkdir()
    with pytest.raises(FileNotFoundError, match="adapter weights not found"):
        lp.StableDiffusionLoRAGenerator(
            pretrained_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
            adapter_dir=empty_adapter,
            device="cpu",
        )
    assert fake_diffusers["pipes"] == []


def test_adapter_loading_error_is_not_silently_ignored(
    fake_diffusers, monkeypatch, tmp_path
):
    adapter = make_adapter(tmp_path)
    original = FakePipe

    class BrokenAdapterPipe(original):
        def __init__(self):
            super().__init__()
            self.fail_lora_load = True

    def make_broken_pipe(cls, model_id, **kwargs):
        pipe = BrokenAdapterPipe()
        fake_diffusers["kwargs"] = (model_id, kwargs)
        fake_diffusers["pipes"].append(pipe)
        return pipe

    monkeypatch.setattr(
        diffusers.StableDiffusionPipeline,
        "from_pretrained",
        classmethod(make_broken_pipe),
    )

    with pytest.raises(RuntimeError, match="Failed to load the selected COCO LoRA adapter"):
        lp.StableDiffusionLoRAGenerator(
            pretrained_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
            adapter_dir=adapter,
            device="cpu",
        )


def test_lora_scale_validation_rejects_invalid_values(fake_diffusers, tmp_path):
    adapter = make_adapter(tmp_path)
    generator = lp.StableDiffusionLoRAGenerator(
        pretrained_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        adapter_dir=adapter,
        device="cpu",
    )
    for invalid in (-0.1, 2.1, float("nan"), float("inf"), "1.0"):
        with pytest.raises((TypeError, ValueError)):
            generator.generate_image("a black motorcycle", lora_scale=invalid)


def test_generate_compatibility_alias_and_save_metadata(fake_diffusers, tmp_path):
    generator = lp.StableDiffusionLoRAGenerator(
        pretrained_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        device="cpu",
        output_dir=tmp_path,
    )
    image, metadata = generator.generate("a small house", seed=9, steps=3)
    saved = generator.save_image(image, metadata)

    assert image.size == (512, 512)
    assert metadata["seed"] == 9
    assert Path(saved).is_file()
    assert Path(saved).with_name(f"{Path(saved).stem}_metadata.txt").is_file()
    assert generator.get_memory_usage()["device"] == "cpu"


def test_cuda_uses_fp16_variant_and_sequential_offload(
    fake_diffusers, monkeypatch
):
    monkeypatch.setattr(lp, "resolve_device", lambda device: torch.device("cuda"))
    generator = lp.StableDiffusionLoRAGenerator(
        pretrained_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        adapter_dir=None,
        device="cuda",
    )

    _, load_kwargs = fake_diffusers["kwargs"]
    pipe = fake_diffusers["pipes"][-1]
    assert load_kwargs["variant"] == "fp16"
    assert generator.dtype == torch.float16
    assert generator.offload_strategy == "sequential_cpu_offload"
    assert pipe.offload_calls == [{"gpu_id": 0, "device": "cuda"}]
    assert pipe.to_calls == []
