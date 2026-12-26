"""Unit tests for the Stable Diffusion inference wrapper.

These tests mock model loading and do not download Hugging Face weights.
The real-model smoke test is run separately.
"""
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from src.inference import diffusion_pipeline as dp
from src.utils.config import InferenceConfig


class FakeScheduler:
    def __init__(self, config=None):
        self.config = config or {"test": True}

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
        self.sequential_offload_calls = []
        self.attention_slicing_calls = 0
        self.last_call_kwargs = None

    def enable_vae_slicing(self):
        self.vae.enable_slicing()

    def enable_attention_slicing(self, *args, **kwargs):
        self.attention_slicing_calls += 1

    def enable_sequential_cpu_offload(self, **kwargs):
        self.sequential_offload_calls.append(kwargs)

    def to(self, device):
        self.to_calls.append(device)
        return self

    def __call__(self, **kwargs):
        self.last_call_kwargs = kwargs
        image = Image.new("RGB", (kwargs["width"], kwargs["height"]))
        return SimpleNamespace(images=[image])


@pytest.fixture
def patched_diffusers(monkeypatch):
    captured = {"load_kwargs": None, "pipes": []}

    def fake_from_pretrained(cls, *args, **kwargs):
        captured["load_kwargs"] = kwargs
        pipe = FakePipe()
        captured["pipes"].append(pipe)
        return pipe

    monkeypatch.setattr(
        dp.StableDiffusionPipeline,
        "from_pretrained",
        classmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(
        dp,
        "SCHEDULER_MAP",
        {name: FakeScheduler for name in dp.SCHEDULER_MAP},
    )
    return captured


def test_resolve_device_cpu_explicit():
    assert dp.resolve_device("cpu").type == "cpu"


def test_resolve_device_auto_without_gpu(monkeypatch):
    monkeypatch.setattr(dp.torch.cuda, "is_available", lambda: False)
    assert dp.resolve_device("auto").type == "cpu"


def test_resolve_device_cuda_rejected_when_unavailable(monkeypatch):
    monkeypatch.setattr(dp.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        dp.resolve_device("cuda")


def test_resolve_device_rejects_unsupported_device():
    with pytest.raises(ValueError, match="Unsupported device type"):
        dp.resolve_device("mps")


def test_cpu_initialization_places_pipeline_on_cpu(patched_diffusers):
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    pipe = patched_diffusers["pipes"][-1]

    assert generator.device.type == "cpu"
    assert generator.dtype == torch.float32
    assert generator.offload_strategy == "none"
    assert pipe.to_calls == [torch.device("cpu")]
    assert pipe.sequential_offload_calls == []


def test_cpu_initialization_tolerates_pipeline_without_vae(monkeypatch):
    def fake_from_pretrained(cls, *args, **kwargs):
        pipe = FakePipe()
        del pipe.vae
        return pipe

    monkeypatch.setattr(
        dp.StableDiffusionPipeline,
        "from_pretrained",
        classmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(
        dp,
        "SCHEDULER_MAP",
        {name: FakeScheduler for name in dp.SCHEDULER_MAP},
    )

    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))

    assert generator.device.type == "cpu"
    assert generator.offload_strategy == "none"


def test_cuda_initialization_uses_sequential_cpu_offload(
    monkeypatch, patched_diffusers
):
    monkeypatch.setattr(dp.torch.cuda, "is_available", lambda: True)
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cuda"))
    pipe = patched_diffusers["pipes"][-1]

    assert generator.device.type == "cuda"
    assert generator.dtype == torch.float16
    assert generator.offload_strategy == "sequential_cpu_offload"
    assert pipe.to_calls == []
    assert pipe.sequential_offload_calls == [
        {"gpu_id": 0, "device": "cuda"}
    ]


def test_pretrained_loading_uses_safetensors_and_default_safety_checker(
    patched_diffusers,
):
    dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    kwargs = patched_diffusers["load_kwargs"]

    assert kwargs["use_safetensors"] is True
    assert "safety_checker" not in kwargs
    assert "requires_safety_checker" not in kwargs


def test_attention_slicing_is_not_enabled(patched_diffusers):
    dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    assert patched_diffusers["pipes"][-1].attention_slicing_calls == 0


def test_generator_applies_default_scheduler_on_init(patched_diffusers):
    generator = dp.StableDiffusionGenerator(
        InferenceConfig(device="cpu", default_scheduler="ddim")
    )
    assert generator.current_scheduler == "ddim"


def test_set_scheduler_valid_name_switches(patched_diffusers):
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    assert generator.set_scheduler("dpm_solver") is True
    assert generator.current_scheduler == "dpm_solver"


def test_pndm_reference_scheduler_can_be_selected(patched_diffusers):
    generator = dp.StableDiffusionGenerator(
        InferenceConfig(device="cpu", default_scheduler="pndm")
    )
    assert generator.current_scheduler == "pndm"

    _, metadata = generator.generate_image(
        prompt="a red sports car on a mountain road",
        num_inference_steps=25,
        guidance_scale=7.5,
        seed=42,
    )
    assert metadata["scheduler"] == "pndm"
    assert metadata["steps"] == 25
    assert metadata["guidance_scale"] == 7.5
    assert metadata["seed"] == 42


def test_set_scheduler_unknown_name_returns_false_and_keeps_current(
    patched_diffusers,
):
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    previous = generator.current_scheduler

    assert generator.set_scheduler("not_a_real_scheduler") is False
    assert generator.current_scheduler == previous


def test_generate_image_rejects_unknown_scheduler(patched_diffusers):
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    with pytest.raises(ValueError, match="Unsupported or unusable scheduler"):
        generator.generate_image(
            prompt="a red apple",
            scheduler="not_a_real_scheduler",
        )


def test_generate_image_empty_prompt_raises_value_error(patched_diffusers):
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    with pytest.raises(ValueError, match="Prompt"):
        generator.generate_image(prompt="   ")


@pytest.mark.parametrize(
    "kwargs, exception, message",
    [
        ({"width": 513}, ValueError, "divisible by 8"),
        ({"height": 511}, ValueError, "divisible by 8"),
        ({"width": 0}, ValueError, "positive"),
        ({"height": -8}, ValueError, "positive"),
        ({"width": 512.0}, TypeError, "integer"),
        ({"num_inference_steps": 0}, ValueError, "positive"),
        ({"num_inference_steps": 1.5}, TypeError, "integer"),
        ({"guidance_scale": float("nan")}, ValueError, "finite"),
        ({"guidance_scale": -1.0}, ValueError, "negative"),
        ({"seed": -1}, ValueError, "between 0 and"),
        ({"seed": 1.5}, TypeError, "integer or None"),
    ],
)
def test_generate_image_rejects_invalid_inputs(
    patched_diffusers, kwargs, exception, message
):
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    with pytest.raises(exception, match=message):
        generator.generate_image(prompt="a red apple", **kwargs)


def test_generate_image_preserves_valid_dimensions(patched_diffusers):
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    image, metadata = generator.generate_image(
        prompt="a red apple",
        width=512,
        height=504,
        num_inference_steps=1,
        seed=123,
    )
    assert metadata["width"] == 512
    assert metadata["height"] == 504
    assert image.size == (512, 504)


def test_generate_image_returns_metadata_and_seed(patched_diffusers):
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    _, metadata = generator.generate_image(
        prompt="a blue car",
        seed=123,
        scheduler="ddim",
        num_inference_steps=1,
    )
    assert metadata["seed"] == 123
    assert metadata["scheduler"] == "ddim"
    assert metadata["prompt"] == "a blue car"
    assert metadata["offload_strategy"] == "none"
    assert metadata["safety_checker_enabled"] is True


def test_generate_image_uses_configured_scheduler_when_omitted(
    patched_diffusers,
):
    generator = dp.StableDiffusionGenerator(
        InferenceConfig(device="cpu", default_scheduler="ddim")
    )
    _, metadata = generator.generate_image(
        prompt="a blue car",
        num_inference_steps=1,
        seed=10,
    )
    assert metadata["scheduler"] == "ddim"


def test_generate_image_random_seed_when_none(patched_diffusers):
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    _, metadata = generator.generate_image(
        prompt="a green tree",
        seed=None,
        num_inference_steps=1,
    )
    assert isinstance(metadata["seed"], int)
    assert 0 <= metadata["seed"] <= dp.MAX_SEED


def test_generation_passes_cpu_random_generator(patched_diffusers):
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    generator.generate_image(
        prompt="a small house", seed=42, num_inference_steps=1
    )
    pipe = patched_diffusers["pipes"][-1]
    passed_generator = pipe.last_call_kwargs["generator"]
    assert passed_generator.device.type == "cpu"
    assert passed_generator.initial_seed() == 42


def test_save_image_writes_png_and_metadata_file(tmp_path, patched_diffusers):
    generator = dp.StableDiffusionGenerator(
        InferenceConfig(device="cpu", output_dir=str(tmp_path))
    )
    image, metadata = generator.generate_image(
        prompt="a small house", num_inference_steps=1
    )
    filepath = generator.save_image(image, metadata)

    assert filepath.startswith(str(tmp_path))
    assert filepath.endswith(".png")
    saved_files = list(tmp_path.iterdir())
    assert any(path.suffix == ".png" for path in saved_files)
    assert any(path.name.endswith("_metadata.txt") for path in saved_files)


def test_save_image_uses_unique_names_for_same_second(
    tmp_path, patched_diffusers
):
    generator = dp.StableDiffusionGenerator(
        InferenceConfig(device="cpu", output_dir=str(tmp_path))
    )
    image, metadata = generator.generate_image(
        prompt="a small house", num_inference_steps=1, seed=7
    )
    first = generator.save_image(image, metadata)
    second = generator.save_image(image, metadata)
    assert first != second


def test_get_memory_usage_on_cpu_returns_note(patched_diffusers):
    generator = dp.StableDiffusionGenerator(InferenceConfig(device="cpu"))
    assert generator.get_memory_usage()["device"] == "cpu"

def test_vae_slicing_is_enabled_directly(patched_diffusers):
    dp.StableDiffusionGenerator(
        InferenceConfig(device="cpu")
    )

    pipe = patched_diffusers["pipes"][-1]

    assert pipe.vae.slicing_enabled is True