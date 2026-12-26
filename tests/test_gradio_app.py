"""Tests for the Gradio Stable Diffusion application layer.

All model operations use a small fake generator. These tests do not download
model weights or run real GPU inference.
"""
from __future__ import annotations

from types import SimpleNamespace

import gradio as gr
import pytest
from PIL import Image

from app import gradio_app as app
from src.utils.config import InferenceConfig


class FakeGenerator:
    instances = []

    def __init__(self, config):
        self.config = config
        self.device = SimpleNamespace(type=config.device)
        self.offload_strategy = (
            "sequential_cpu_offload" if config.device == "cuda" else "none"
        )
        self.generate_calls = []
        self.save_calls = []
        self.memory = {
            "allocated_gb": 0.5,
            "reserved_gb": 0.7,
            "max_allocated_gb": 0.9,
            "total_gb": 4.0,
        }
        self.instances.append(self)

    def get_memory_usage(self):
        return self.memory

    def generate_image(self, **kwargs):
        self.generate_calls.append(kwargs)
        image = Image.new("RGB", (kwargs["width"], kwargs["height"]))
        metadata = {
            "model_id": self.config.pretrained_model_id,
            "prompt": kwargs["prompt"],
            "width": kwargs["width"],
            "height": kwargs["height"],
            "steps": kwargs["num_inference_steps"],
            "guidance_scale": kwargs["guidance_scale"],
            "scheduler": kwargs["scheduler"],
            "seed": 123 if kwargs["seed"] is None else kwargs["seed"],
            "generation_time": 1.25,
            "device": kwargs.get("device", self.config.device),
            "dtype": "torch.float16",
            "offload_strategy": self.offload_strategy,
        }
        return image, metadata

    def save_image(self, image, metadata):
        self.save_calls.append((image, metadata))
        return "outputs/fake_image.png"


@pytest.fixture
def ui_with_fake_generator(monkeypatch):
    FakeGenerator.instances = []
    monkeypatch.setattr(app, "StableDiffusionGenerator", FakeGenerator)
    ui = app.StableDiffusionUI(
        base_config=InferenceConfig(
            default_scheduler="euler_a",
            output_dir="outputs",
        )
    )
    return ui


def test_sd21_is_not_exposed_as_a_supported_backend():
    visible_choices = list(app.MODEL_CHOICES) + [app.LORA_MODEL_CHOICE]

    assert visible_choices == [
        "Stable Diffusion 1.5 (Recommended)",
        "Stable Diffusion 1.5 + COCO LoRA (Experimental)",
    ]
    assert "Stable Diffusion 2.1" not in visible_choices


def test_initialize_generator_loads_selected_model(ui_with_fake_generator):
    ui = ui_with_fake_generator

    status = ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "Auto (Recommended)",
    )

    assert "Model loaded successfully" in status
    assert ui.generator is not None
    assert ui._active_config_key == (
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "auto",
    )
    assert len(FakeGenerator.instances) == 1


def test_initialize_same_configuration_does_not_reload(ui_with_fake_generator):
    ui = ui_with_fake_generator
    first_status = ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "Auto (Recommended)",
    )
    second_status = ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "Auto (Recommended)",
    )

    assert "Model loaded successfully" in first_status
    assert "already initialized" in second_status
    assert len(FakeGenerator.instances) == 1


def test_initialize_different_configuration_replaces_generator(
    ui_with_fake_generator,
):
    ui = ui_with_fake_generator
    ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "Auto (Recommended)",
    )
    old_generator = ui.generator

    status = ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "CPU (Slower)",
    )

    assert "Model loaded successfully" in status
    assert len(FakeGenerator.instances) == 2
    assert ui.generator is not old_generator
    assert ui._active_config_key == (
        app.SD15_MODEL_ID,
        "cpu",
    )


@pytest.mark.parametrize(
    "model_choice,device_choice",
    [
        ("Unknown model", "Auto (Recommended)"),
        ("Stable Diffusion 2.1", "CPU (Slower)"),
        ("Stable Diffusion 1.5 (Recommended)", "Unknown device"),
    ],
)
def test_initialize_rejects_unknown_choices(
    ui_with_fake_generator, model_choice, device_choice
):
    status = ui_with_fake_generator.initialize_generator(
        model_choice, device_choice
    )
    assert status.startswith("Initialization failed")
    assert FakeGenerator.instances == []


def test_initialize_failure_leaves_no_partially_loaded_generator(
    monkeypatch,
):
    class BrokenGenerator:
        def __init__(self, config):
            raise RuntimeError("load failed")

    monkeypatch.setattr(app, "StableDiffusionGenerator", BrokenGenerator)
    ui = app.StableDiffusionUI()

    status = ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "CPU (Slower)",
    )

    assert "load failed" in status
    assert ui.generator is None
    assert ui._active_config_key is None


def test_generate_without_initialized_model_returns_message(
    ui_with_fake_generator,
):
    result = ui_with_fake_generator.generate_image(
        "a red car", "", 512, 512, 20, 7.5, "euler_a", -1, True
    )
    image, info, saved_path, gallery, history = result

    assert image is None
    assert "initialize the model" in info
    assert saved_path == ""
    assert gallery == []
    assert history == []


def test_generate_image_updates_session_history(ui_with_fake_generator):
    ui = ui_with_fake_generator
    ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "CPU (Slower)",
    )

    image, info, saved_path, gallery, history = ui.generate_image(
        "a red car", "", 512, 512, 20, 7.5, "euler_a", 42, True
    )

    assert image.size == (512, 512)
    assert "Generation complete" in info
    assert "Seed: 42" in info
    assert saved_path == "outputs/fake_image.png"
    assert len(gallery) == 1
    assert len(history) == 1
    assert gallery[0][0] is image
    assert "seed 42" in gallery[0][1]


def test_random_seed_sentinel_is_passed_as_none(ui_with_fake_generator):
    ui = ui_with_fake_generator
    ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "CPU (Slower)",
    )
    ui.generate_image(
        "a red car", "", 512, 512, 20, 7.5, "euler_a", -1, False
    )

    assert FakeGenerator.instances[-1].generate_calls[0]["seed"] is None


def test_fractional_seed_is_rejected_without_generation(
    ui_with_fake_generator,
):
    ui = ui_with_fake_generator
    ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "CPU (Slower)",
    )

    image, info, saved_path, gallery, history = ui.generate_image(
        "a red car", "", 512, 512, 20, 7.5, "euler_a", 42.5, True
    )

    assert image is None
    assert "whole number" in info
    assert saved_path == ""
    assert FakeGenerator.instances[-1].generate_calls == []
    assert gallery == []
    assert history == []


def test_generation_error_preserves_existing_history(
    ui_with_fake_generator,
):
    ui = ui_with_fake_generator
    ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "CPU (Slower)",
    )
    existing = [(Image.new("RGB", (8, 8)), "previous")]

    FakeGenerator.instances[-1].generate_image = lambda **kwargs: (
        (_ for _ in ()).throw(RuntimeError("generation broke"))
    )

    image, info, saved_path, gallery, history = ui.generate_image(
        "a red car", "", 512, 512, 20, 7.5, "euler_a", 42, True, existing
    )

    assert image is None
    assert "generation broke" in info
    assert saved_path == ""
    assert gallery == existing
    assert history == existing


def test_history_is_limited_to_ten_images(ui_with_fake_generator):
    ui = ui_with_fake_generator
    ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "CPU (Slower)",
    )
    history = [
        (Image.new("RGB", (8, 8)), f"old {index}")
        for index in range(10)
    ]

    _, _, _, gallery, updated_history = ui.generate_image(
        "new image", "", 512, 512, 20, 7.5, "euler_a", 8, False, history
    )

    assert len(gallery) == 10
    assert len(updated_history) == 10
    assert updated_history[-1][1].endswith("seed 8")
    assert updated_history[0][1] == "old 1"


def test_clear_history_returns_empty_gallery_and_state():
    history = [(Image.new("RGB", (8, 8)), "one")]
    assert app.StableDiffusionUI.clear_history(history) == ([], [])


def test_get_memory_info_before_initialization():
    ui = app.StableDiffusionUI()
    assert ui.get_memory_info() == "Model not loaded."


def test_get_memory_info_after_initialization(ui_with_fake_generator):
    ui = ui_with_fake_generator
    ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "CPU (Slower)",
    )
    info = ui.get_memory_info()

    assert "Allocated: 0.50 GB" in info
    assert "Total: 4.00 GB" in info


def test_scheduler_information_is_available():
    assert "Euler Ancestral" in app.StableDiffusionUI.show_scheduler_info(
        "euler_a"
    )
    assert "Unknown" in app.StableDiffusionUI.show_scheduler_info(
        "not_a_scheduler"
    )


def test_create_interface_builds_gradio_blocks(ui_with_fake_generator):
    interface = ui_with_fake_generator.create_interface()
    assert isinstance(interface, gr.Blocks)


@pytest.mark.parametrize(
    "argument, value",
    [
        ("width", 512.5),
        ("height", 511.5),
        ("steps", 20.5),
    ],
)
def test_fractional_generation_parameters_are_rejected(
    ui_with_fake_generator, argument, value
):
    ui = ui_with_fake_generator
    ui.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)",
        "CPU (Slower)",
    )
    parameters = {
        "prompt": "a red car",
        "negative_prompt": "",
        "width": 512,
        "height": 512,
        "steps": 20,
        "guidance": 7.5,
        "scheduler": "euler_a",
        "seed": 42,
        "save_image": False,
    }
    parameters[argument] = value

    image, info, saved_path, gallery, history = ui.generate_image(**parameters)

    assert image is None
    assert "whole number" in info
    assert saved_path == ""
    assert FakeGenerator.instances[-1].generate_calls == []
    assert gallery == []
    assert history == []


def test_main_defaults_to_local_only(monkeypatch):
    launch_calls = []

    class FakeInterface:
        def queue(self, **kwargs):
            return self

        def launch(self, **kwargs):
            launch_calls.append(kwargs)

    class FakeUI:
        def __init__(self, base_config):
            self.base_config = base_config

        def create_interface(self):
            return FakeInterface()

    fake_config = SimpleNamespace(inference=InferenceConfig())

    loaded_config_paths = []
    monkeypatch.setattr(
        app, "load_config",
        lambda path: (loaded_config_paths.append(path) or fake_config),
    )
    monkeypatch.setattr(app, "StableDiffusionUI", FakeUI)
    monkeypatch.setattr(app.gr, "themes", SimpleNamespace(Soft=lambda: "soft"))

    app.main([])

    assert len(launch_calls) == 1
    assert launch_calls[0]["share"] is False
    assert loaded_config_paths == ["configs/elevance_sd15_reference.yaml"]


def test_main_enables_temporary_sharing_only_with_flag(monkeypatch):
    launch_calls = []

    class FakeInterface:
        def queue(self, **kwargs):
            return self

        def launch(self, **kwargs):
            launch_calls.append(kwargs)

    class FakeUI:
        def __init__(self, base_config):
            self.base_config = base_config

        def create_interface(self):
            return FakeInterface()

    fake_config = SimpleNamespace(inference=InferenceConfig())

    monkeypatch.setattr(app, "load_config", lambda path: fake_config)
    monkeypatch.setattr(app, "StableDiffusionUI", FakeUI)
    monkeypatch.setattr(app.gr, "themes", SimpleNamespace(Soft=lambda: "soft"))

    app.main(["--share"])

    assert len(launch_calls) == 1
    assert launch_calls[0]["share"] is True


def test_main_accepts_config_override(monkeypatch):
    loaded_config_paths = []

    class FakeInterface:
        def queue(self, **kwargs):
            return self

        def launch(self, **kwargs):
            return None

    class FakeUI:
        def __init__(self, base_config):
            self.base_config = base_config

        def create_interface(self):
            return FakeInterface()

    fake_config = SimpleNamespace(inference=InferenceConfig())
    monkeypatch.setattr(
        app,
        "load_config",
        lambda path: (loaded_config_paths.append(path) or fake_config),
    )
    monkeypatch.setattr(app, "StableDiffusionUI", FakeUI)
    monkeypatch.setattr(app.gr, "themes", SimpleNamespace(Soft=lambda: "soft"))

    app.main(["--config", "configs/sd_baseline.yaml"])

    assert loaded_config_paths == ["configs/sd_baseline.yaml"]


def test_prompt_token_inspection_requires_initialized_model():
    ui = app.StableDiffusionUI()
    report = ui.inspect_prompts("a red car", "blurry")
    assert "Initialize the model" in report


def test_prompt_token_inspection_warns_when_text_exceeds_model_limit():
    class FakeTokenizer:
        model_max_length = 77

        def __call__(self, text, **kwargs):
            return {"input_ids": list(range(len(text.split()) + 2))}

    ui = app.StableDiffusionUI()
    ui.generator = SimpleNamespace(
        pipe=SimpleNamespace(tokenizer=FakeTokenizer())
    )

    prompt = " ".join(["word"] * 80)
    report = ui.inspect_prompts(prompt, "low quality")

    assert "Prompt: 82/77 tokens" in report
    assert "WARNING" in report
    assert "Negative prompt: 4/77 tokens. OK." in report


def test_prompt_token_inspection_reports_safe_prompt_lengths():
    class FakeTokenizer:
        model_max_length = 77

        def __call__(self, text, **kwargs):
            return {"input_ids": list(range(len(text.split()) + 2))}

    ui = app.StableDiffusionUI()
    ui.generator = SimpleNamespace(
        pipe=SimpleNamespace(tokenizer=FakeTokenizer())
    )

    report = ui.inspect_prompts("a red car", "blurry and distorted")

    assert "Prompt: 4/77 tokens. OK." in report
    assert "Negative prompt: 5/77 tokens. OK." in report
