from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.project_showcase import (
    StageResult,
    create_run_directory,
    expand_path,
    overall_status,
    parse_stage_selection,
    _write_gallery,
    _write_json,
    _write_markdown_summary,
)


def test_expand_path_resolves_relative_to_project_root():
    resolved = expand_path("configs/showcase.yaml")
    assert resolved is not None
    assert resolved.name == "showcase.yaml"
    assert resolved.parent.name == "configs"


def test_expand_path_expands_windows_environment_variable(monkeypatch):
    monkeypatch.setenv("SHOWCASE_TEST_HOME", "C:/test-user")
    assert expand_path("%SHOWCASE_TEST_HOME%/runs") == Path("C:/test-user/runs")


def test_create_run_directory_never_reuses_existing(tmp_path):
    first_id, first = create_run_directory(tmp_path)
    second_id, second = create_run_directory(tmp_path)
    assert first_id != second_id
    assert first.is_dir() and second.is_dir()
    assert first != second


def test_parse_stage_selection_defaults_to_all_tasks():
    assert parse_stage_selection(None) == {1, 2, 3, 4, 5, 6}


def test_parse_stage_selection_accepts_subset():
    assert parse_stage_selection("1, 3,6") == {1, 3, 6}


@pytest.mark.parametrize("value", ["0", "7", "", "1,x", "1,2,9"])
def test_parse_stage_selection_rejects_invalid_selection(value):
    with pytest.raises(ValueError):
        parse_stage_selection(value)


def test_overall_status_does_not_hide_skips():
    now = "2026-12-17T00:00:00+00:00"
    results = [
        StageResult(1, "one", "PASS", "ok", now, now, 0.1),
        StageResult(2, "two", "SKIPPED", "missing", now, now, 0.0),
    ]
    assert overall_status(results) == "COMPLETED_WITH_SKIPS"


def test_overall_status_fails_if_any_stage_failed():
    now = "2026-12-17T00:00:00+00:00"
    results = [
        StageResult(1, "one", "PASS", "ok", now, now, 0.1),
        StageResult(2, "two", "FAIL", "broken", now, now, 0.1),
    ]
    assert overall_status(results) == "FAILED"


def test_summary_json_markdown_and_gallery_are_written(tmp_path):
    now = "2026-12-17T00:00:00+00:00"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    image = run_dir / "sample.png"
    image.write_bytes(b"placeholder-image")
    result = StageResult(
        3,
        "GAN <baseline>",
        "PASS",
        "Generated sample",
        now,
        now,
        0.3,
        metrics={"seed": 42},
        artifacts=[str(image)],
    )
    _write_json(run_dir / "summary.json", {"stages": [result.__dict__]})
    _write_markdown_summary(run_dir, "run", "quick", [result], {"python": "3.10", "device_requested": "auto"}, "PASSED")
    gallery = _write_gallery(run_dir, [result])

    assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["stages"][0]["task"] == 3
    assert "GAN <baseline>" in (run_dir / "summary.md").read_text(encoding="utf-8")
    gallery_text = gallery.read_text(encoding="utf-8")
    assert "sample.png" in gallery_text
    assert "GAN &lt;baseline&gt;" in gallery_text


def test_showcase_settings_loads_repository_config():
    from app.project_showcase import load_showcase_settings

    settings = load_showcase_settings(PROJECT_ROOT / "configs" / "showcase.yaml")
    assert settings.seed == 42
    assert settings.width == 512
    assert settings.height == 512
    assert settings.coco_config.name == "coco_caption.yaml"
    assert settings.samples_per_prompt == 1


def test_save_tensor_grid_supports_multiple_samples_per_prompt(tmp_path):
    torch = pytest.importorskip("torch")
    from app.project_showcase import _save_tensor_grid

    images = torch.rand(4, 3, 16, 16)
    output = tmp_path / "grid.png"
    _save_tensor_grid(
        images,
        ["First prompt", "Second prompt"],
        output,
        "Test grid",
        samples_per_prompt=2,
    )
    assert output.is_file()
    from PIL import Image
    with Image.open(output) as image:
        assert image.size[0] > 16
        assert image.size[1] > 16


def test_run_showcase_handles_stage_results_and_tuple_results(monkeypatch, tmp_path):
    from argparse import Namespace
    import app.project_showcase as showcase

    now = "2026-12-17T00:00:00+00:00"

    def result(task, status="PASS"):
        return StageResult(task, f"Task {task}", status, f"Task {task} message", now, now, 0.01)

    monkeypatch.setattr(showcase, "_write_environment", lambda run_dir, device: {"python": "3.10", "device_requested": device})
    monkeypatch.setattr(showcase, "_run_task1", lambda *args: result(1))
    monkeypatch.setattr(showcase, "_run_task2", lambda *args: result(2))
    monkeypatch.setattr(showcase, "_quick_gan_check", lambda task, *args: result(task, "SKIPPED"))
    monkeypatch.setattr(showcase, "_run_task5", lambda *args: (result(5, "PARTIAL"), None))
    monkeypatch.setattr(showcase, "_run_task6", lambda *args: (result(6), object()))

    args = Namespace(
        profile="quick",
        config=PROJECT_ROOT / "configs" / "showcase.yaml",
        device="cpu",
        output_root=tmp_path,
        image_checks=None,
        gan_baseline_checkpoint=None,
        gan_attention_checkpoint=None,
        adapter_dir=None,
        only=None,
        launch_ui=False,
    )
    code, run_dir, results = showcase.run_showcase(args)

    assert code == 1  # Selected tasks were skipped/partial, so this run is not complete.
    assert len(results) == 6
    assert results[2].status == "SKIPPED"
    assert results[4].status == "PARTIAL"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall_status"] == "COMPLETED_WITH_SKIPS"
    assert (run_dir / "summary.md").is_file()
    assert (run_dir / "gallery" / "index.html").is_file()


def test_launch_ui_requires_task_six_to_be_selected():
    from argparse import Namespace
    from app.project_showcase import run_showcase

    args = Namespace(
        profile="full",
        config=Path("does-not-need-to-exist.yaml"),
        device="cuda",
        output_root=None,
        image_checks=None,
        gan_baseline_checkpoint=None,
        gan_attention_checkpoint=None,
        adapter_dir=None,
        only="1,2,3,4,5",
        launch_ui=True,
    )
    with pytest.raises(ValueError, match="requires Task 6"):
        run_showcase(args)

def test_run_showcase_succeeds_when_only_selected_stages_pass(monkeypatch, tmp_path):
    from argparse import Namespace
    import app.project_showcase as showcase

    now = "2026-12-17T00:00:00+00:00"

    def result(task, status="PASS"):
        return StageResult(task, f"Task {task}", status, f"Task {task} message", now, now, 0.01)

    monkeypatch.setattr(showcase, "_write_environment", lambda run_dir, device: {"python": "3.10", "device_requested": device})
    monkeypatch.setattr(showcase, "_run_task1", lambda *args: result(1))
    monkeypatch.setattr(showcase, "_run_task2", lambda *args: result(2))
    monkeypatch.setattr(showcase, "_run_task6", lambda *args: (result(6), object()))

    args = Namespace(
        profile="quick",
        config=PROJECT_ROOT / "configs" / "showcase.yaml",
        device="cpu",
        output_root=tmp_path,
        image_checks=None,
        gan_baseline_checkpoint=None,
        gan_attention_checkpoint=None,
        adapter_dir=None,
        only="1,2,6",
        launch_ui=False,
    )
    code, run_dir, results = showcase.run_showcase(args)

    assert code == 0
    assert [item.status for item in results if item.task in {1, 2, 6}] == ["PASS", "PASS", "PASS"]
    assert all(item.status == "SKIPPED" for item in results if item.task in {3, 4, 5})
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall_status"] == "COMPLETED_WITH_SKIPS"


def test_collect_environment_records_direct_runtime_dependencies():
    from app.project_showcase import collect_environment

    environment = collect_environment("cpu")
    packages = environment["packages"]

    expected = {
        "torch",
        "transformers",
        "diffusers",
        "accelerate",
        "peft",
        "datasets",
        "huggingface-hub",
        "safetensors",
        "gradio",
        "numpy",
        "pandas",
        "matplotlib",
        "scikit-learn",
        "wandb",
        "pytest",
        "Pillow",
        "PyYAML",
    }
    assert expected.issubset(packages)
    assert all(packages[name] for name in expected)

