"""Tests for the Gradio session library and image workflow controls."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from app import gradio_app as app
from src.utils.config import InferenceConfig


class RecordingGenerator:
    instances = []

    def __init__(self, config):
        self.config = config
        self.device = SimpleNamespace(type=config.device)
        self.offload_strategy = "none"
        self.calls = []
        self.instances.append(self)

    def get_memory_usage(self):
        return {"note": "test"}

    def generate_image(self, **kwargs):
        self.calls.append(kwargs.copy())
        image = Image.new("RGB", (kwargs["width"], kwargs["height"]), "navy")
        metadata = {
            "model_id": self.config.pretrained_model_id,
            "prompt": kwargs["prompt"],
            "negative_prompt": kwargs["negative_prompt"],
            "width": kwargs["width"],
            "height": kwargs["height"],
            "steps": kwargs["num_inference_steps"],
            "guidance_scale": kwargs["guidance_scale"],
            "scheduler": kwargs["scheduler"],
            "seed": 42 if kwargs["seed"] is None else kwargs["seed"],
            "generation_time": 0.5,
            "device": "cpu",
            "dtype": "torch.float32",
            "offload_strategy": "none",
        }
        return image, metadata

    def save_image(self, image, metadata, output_dir=None):
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"test_{len(self.calls):02d}_{metadata['seed']}.png"
        image.save(path)
        path.with_name(path.stem + "_metadata.txt").write_text(
            "Stable Diffusion Generation Metadata", encoding="utf-8"
        )
        return str(path)


@pytest.fixture
def ui(tmp_path, monkeypatch):
    RecordingGenerator.instances = []
    monkeypatch.setattr(app, "StableDiffusionGenerator", RecordingGenerator)
    instance = app.StableDiffusionUI(
        InferenceConfig(
            pretrained_model_id=app.SD15_MODEL_ID,
            device="cpu",
            default_scheduler="pndm",
            output_dir=str(tmp_path / "studio"),
        )
    )
    assert "Model loaded successfully" in instance.initialize_generator(
        "Stable Diffusion 1.5 (Recommended)", "CPU (Slower)"
    )
    return instance


def generate(ui, history=None, session_id="session-a", seed=42):
    return ui.generate_image(
        prompt="a red motorcycle on an alpine road",
        negative_prompt="cars, blur, watermark",
        width=768,
        height=512,
        steps=25,
        guidance=7.5,
        scheduler="pndm",
        seed=seed,
        save_image=True,
        history=history or [],
        lora_scale=1.0,
        session_id=session_id,
    )


@pytest.mark.parametrize(
    "preset, expected",
    [
        ("Square 1:1 · 512 × 512", (512, 512)),
        ("Portrait 2:3 · 512 × 768", (512, 768)),
        ("Landscape 3:2 · 768 × 512", (768, 512)),
        ("Wide 16:9 · 768 × 432", (768, 432)),
        ("Story 9:16 · 432 × 768", (432, 768)),
    ],
)
def test_aspect_ratio_presets(preset, expected):
    assert app.StableDiffusionUI.resolve_aspect_ratio(preset, 640, 640) == expected


def test_custom_aspect_ratio_preserves_manual_dimensions():
    assert app.StableDiffusionUI.resolve_aspect_ratio(
        "Custom dimensions", 640, 448
    ) == (640, 448)


def test_negative_prompt_presets_are_editable():
    for preset in app.NEGATIVE_PROMPT_PRESETS:
        value = app.StableDiffusionUI.apply_negative_prompt_preset(preset, "old")
        assert isinstance(value, str) and value.strip()
    assert app.StableDiffusionUI.apply_negative_prompt_preset(
        "Custom / leave unchanged", "my custom negative"
    ) == "my custom negative"


def test_generation_saves_session_folder_and_json_metadata(ui, tmp_path):
    image, info, saved_path, gallery, history = generate(ui, session_id="session-one")
    session_dir = tmp_path / "studio" / "sessions" / "session-one"
    assert image.size == (768, 512)
    assert session_dir.is_dir()
    assert len(gallery) == len(history) == 1
    assert Path(history[0]["image_path"]).is_file()
    assert Path(history[0]["metadata_path"]).is_file()
    assert "session-one" in saved_path
    sidecar = json.loads(Path(history[0]["metadata_path"]).read_text(encoding="utf-8"))
    assert sidecar["prompt"] == "a red motorcycle on an alpine road"
    assert sidecar["negative_prompt"] == "cars, blur, watermark"
    assert sidecar["width"] == 768
    assert sidecar["scheduler"] == "pndm"
    assert sidecar["seed"] == 42


def test_sessions_are_isolated(ui):
    _, _, _, _, first = generate(ui, session_id="browser-a")
    _, _, _, _, second = generate(ui, session_id="browser-b")
    first_path = Path(first[0]["image_path"])
    second_path = Path(second[0]["image_path"])
    assert first_path != second_path
    assert "browser-a" in str(first_path)
    assert "browser-b" in str(second_path)


def test_session_id_is_sanitized(ui):
    safe = ui._resolve_session_id("../../evil session/..")
    assert safe and "/" not in safe and "\\" not in safe and ".." not in safe


def test_history_selector_and_individual_download(ui):
    _, _, _, _, history = generate(ui)
    latest, dropdown = ui.get_history_controls(history, "session-a")
    assert latest == history[0]["image_path"]
    assert dropdown.value == history[0]["id"]
    assert len(dropdown.choices) == 1
    assert ui.get_selected_download(history[0]["id"], history) == history[0]["image_path"]


def test_session_zip_contains_images_and_metadata(ui):
    generate(ui, session_id="archive-session")
    archive_path, status = ui.export_session_history("archive-session")
    assert archive_path is not None
    assert "Exported 1 image" in status
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
    assert any(name.endswith(".png") for name in names)
    assert any(name.endswith("_metadata.txt") for name in names)
    assert any(name.endswith("_metadata.json") for name in names)


def test_regenerate_selected_reuses_original_settings_and_seed(ui):
    _, _, _, _, history = generate(ui, session_id="repeat-session", seed=9876)
    original_call = RecordingGenerator.instances[-1].calls[-1].copy()
    image, info, saved_path, gallery, updated = ui.regenerate_selected(
        history[-1]["id"], history, "repeat-session"
    )
    replay_call = RecordingGenerator.instances[-1].calls[-1]
    assert replay_call == original_call
    assert image.size == (768, 512)
    assert len(updated) == 2
    assert updated[-1]["metadata"]["seed"] == 9876
    assert updated[-1]["metadata"]["negative_prompt"] == "cars, blur, watermark"
    assert len(gallery) == 2


def test_regenerate_without_selection_is_safe(ui):
    result = ui.regenerate_selected(None, [], "session-a")
    assert result[0] is None
    assert "Select a generation" in result[1]


def test_clearing_gallery_does_not_delete_saved_images(ui):
    _, _, _, _, history = generate(ui, session_id="clear-session")
    image_path = Path(history[0]["image_path"])
    assert ui.clear_history(history) == ([], [])
    assert image_path.is_file()


def test_history_is_capped_at_thirty_items(ui):
    history = []
    for seed in range(31):
        _, _, _, _, history = generate(
            ui, history=history, session_id="cap-session", seed=seed
        )
    assert len(history) == app.MAX_HISTORY_ITEMS
    assert history[-1]["metadata"]["seed"] == 30
