from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import pytest
from PIL import Image

from app import gradio_app as app
from src.utils.config import InferenceConfig


class FakeBaseGenerator:
    instances = []

    def __init__(self, config):
        self.config = config
        self.device = SimpleNamespace(type=config.device)
        self.offload_strategy = "sequential_cpu_offload" if config.device == "cuda" else "none"
        self.calls = []
        self.save_calls = []
        self.instances.append(self)

    def get_memory_usage(self):
        return {"device": "cpu", "note": "mock CPU"}

    def generate_image(self, **kwargs):
        self.calls.append(kwargs)
        image = Image.new("RGB", (kwargs["width"], kwargs["height"]))
        return image, {
            "backend": "sd15_base",
            "model_id": self.config.pretrained_model_id,
            "prompt": kwargs["prompt"],
            "width": kwargs["width"],
            "height": kwargs["height"],
            "steps": kwargs["num_inference_steps"],
            "guidance_scale": kwargs["guidance_scale"],
            "scheduler": kwargs["scheduler"],
            "seed": kwargs["seed"] or 7,
            "generation_time": 0.1,
            "device": "cpu",
            "dtype": "torch.float32",
            "offload_strategy": self.offload_strategy,
        }

    def save_image(self, image, metadata, output_dir=None):
        folder = Path(output_dir or "outputs")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "base.png"
        image.save(path)
        self.save_calls.append((image, metadata, str(path)))
        path.with_name(path.stem + "_metadata.txt").write_text("fake base metadata", encoding="utf-8")
        return str(path)


class FakeLoRAGenerator:
    instances = []

    def __init__(
        self,
        *,
        pretrained_model_id,
        adapter_dir,
        device,
        default_scheduler,
        output_dir,
    ):
        self.pretrained_model_id = pretrained_model_id
        self.adapter_dir = Path(adapter_dir)
        self.device = SimpleNamespace(type="cpu" if device == "auto" else device)
        self.offload_strategy = "none"
        self.default_scheduler = default_scheduler
        self.output_dir = output_dir
        self.calls = []
        self.save_calls = []
        self.instances.append(self)

    def get_memory_usage(self):
        return {"device": "cpu", "note": "mock CPU"}

    def generate_image(self, **kwargs):
        self.calls.append(kwargs)
        image = Image.new("RGB", (kwargs["width"], kwargs["height"]))
        return image, {
            "backend": "sd15_coco_lora",
            "model_id": self.pretrained_model_id,
            "adapter_dir": str(self.adapter_dir),
            "lora_scale": kwargs["lora_scale"],
            "prompt": kwargs["prompt"],
            "width": kwargs["width"],
            "height": kwargs["height"],
            "steps": kwargs["num_inference_steps"],
            "guidance_scale": kwargs["guidance_scale"],
            "scheduler": kwargs["scheduler"],
            "seed": kwargs["seed"] or 7,
            "generation_time": 0.1,
            "device": "cpu",
            "dtype": "torch.float32",
            "offload_strategy": self.offload_strategy,
        }

    def save_image(self, image, metadata, output_dir=None):
        folder = Path(output_dir or "outputs")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "lora.png"
        image.save(path)
        self.save_calls.append((image, metadata, str(path)))
        path.with_name(path.stem + "_metadata.txt").write_text("fake LoRA metadata", encoding="utf-8")
        return str(path)


def build_ui(monkeypatch):
    FakeBaseGenerator.instances = []
    FakeLoRAGenerator.instances = []
    monkeypatch.setattr(app, "StableDiffusionGenerator", FakeBaseGenerator)
    monkeypatch.setattr(app, "StableDiffusionLoRAGenerator", FakeLoRAGenerator)
    return app.StableDiffusionUI(
        base_config=InferenceConfig(default_scheduler="euler_a", output_dir="outputs")
    )


def make_adapter(tmp_path: Path) -> Path:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "pytorch_lora_weights.safetensors").write_bytes(b"mock weights")
    return adapter


def test_lora_backend_loads_current_sd15_adapter_and_caches(monkeypatch, tmp_path):
    ui = build_ui(monkeypatch)
    adapter = make_adapter(tmp_path)

    first = ui.initialize_generator(
        app.LORA_MODEL_CHOICE,
        "CPU (Slower)",
        str(adapter),
    )
    second = ui.initialize_generator(
        app.LORA_MODEL_CHOICE,
        "CPU (Slower)",
        str(adapter),
    )

    assert "Model loaded successfully" in first
    assert "already initialized" in second
    assert len(FakeLoRAGenerator.instances) == 1
    assert FakeLoRAGenerator.instances[0].pretrained_model_id == app.SD15_MODEL_ID
    assert FakeLoRAGenerator.instances[0].adapter_dir == adapter.resolve()
    assert ui._active_backend == "lora"


def test_switching_backend_replaces_previous_generator(monkeypatch, tmp_path):
    ui = build_ui(monkeypatch)
    adapter = make_adapter(tmp_path)

    ui.initialize_generator("Stable Diffusion 1.5 (Recommended)", "CPU (Slower)")
    base = ui.generator
    status = ui.initialize_generator(app.LORA_MODEL_CHOICE, "CPU (Slower)", str(adapter))

    assert "Backend: lora" in status
    assert ui.generator is not base
    assert ui._active_backend == "lora"
    assert len(FakeBaseGenerator.instances) == 1
    assert len(FakeLoRAGenerator.instances) == 1


def test_missing_adapter_fails_without_leaving_base_backend_active(monkeypatch, tmp_path):
    ui = build_ui(monkeypatch)
    ui.initialize_generator("Stable Diffusion 1.5 (Recommended)", "CPU (Slower)")

    status = ui.initialize_generator(
        app.LORA_MODEL_CHOICE,
        "CPU (Slower)",
        str(tmp_path / "missing_adapter"),
    )

    assert status.startswith("Initialization failed")
    assert "adapter directory does not exist" in status
    assert ui.generator is None
    assert ui._active_backend is None


def test_lora_generation_forwards_strength_and_saves_metadata(monkeypatch, tmp_path):
    ui = build_ui(monkeypatch)
    adapter = make_adapter(tmp_path)
    ui.initialize_generator(app.LORA_MODEL_CHOICE, "CPU (Slower)", str(adapter))

    image, info, saved_path, gallery, history = ui.generate_image(
        "a black motorcycle", "blurry", 512, 512, 25, 7.5, "euler_a", 42, True,
        None, 1.3,
    )

    generator = FakeLoRAGenerator.instances[-1]
    assert image.size == (512, 512)
    assert generator.calls[0]["lora_scale"] == 1.3
    assert "LoRA strength: 1.3" in info
    assert "lora.png" in saved_path
    assert len(gallery) == len(history) == 1
    assert "seed 42" in gallery[0][1]


@pytest.mark.parametrize("scale", [-0.1, 2.1, float("nan"), float("inf"), "1.0"])
def test_invalid_lora_strength_is_rejected_before_generation(
    monkeypatch, tmp_path, scale
):
    ui = build_ui(monkeypatch)
    adapter = make_adapter(tmp_path)
    ui.initialize_generator(app.LORA_MODEL_CHOICE, "CPU (Slower)", str(adapter))

    image, info, saved_path, gallery, history = ui.generate_image(
        "a black motorcycle", "", 512, 512, 25, 7.5, "euler_a", 42, False,
        None, scale,
    )

    assert image is None
    assert "LoRA strength" in info
    assert saved_path == ""
    assert FakeLoRAGenerator.instances[-1].calls == []
    assert gallery == history == []


def test_lora_backend_is_available_in_existing_gradio_interface(monkeypatch):
    ui = build_ui(monkeypatch)
    interface = ui.create_interface()
    assert isinstance(interface, gr.Blocks)


def test_lora_constructor_failure_is_visible_and_does_not_fallback(
    monkeypatch, tmp_path
):
    ui = build_ui(monkeypatch)
    adapter = make_adapter(tmp_path)

    class BrokenLoRAGenerator:
        def __init__(self, **kwargs):
            raise RuntimeError("adapter load failed")

    monkeypatch.setattr(app, "StableDiffusionLoRAGenerator", BrokenLoRAGenerator)
    status = ui.initialize_generator(app.LORA_MODEL_CHOICE, "CPU (Slower)", str(adapter))

    assert status.startswith("Initialization failed: adapter load failed")
    assert ui.generator is None
    assert ui._active_backend is None
