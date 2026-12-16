import pytest

from src.training.sd_lora_config import SDLoRAConfig
from src.training.sd_lora_trainer import (
    _build_checkpoint_config,
    _make_lr_lambda,
    _optimizer_step_succeeded,
    _validate_resume_checkpoint,
)


def test_cosine_schedule_has_linear_warmup_and_decay():
    schedule = _make_lr_lambda(warmup_steps=2, total_steps=4)
    assert schedule(0) == pytest.approx(0.5)
    assert schedule(1) == pytest.approx(1.0)
    assert schedule(2) == pytest.approx(1.0)
    assert schedule(3) == pytest.approx(0.5)
    assert schedule(4) == pytest.approx(0.0)


def test_schedule_handles_no_warmup():
    schedule = _make_lr_lambda(warmup_steps=0, total_steps=2)
    assert schedule(0) == pytest.approx(1.0)
    assert schedule(2) == pytest.approx(0.0)


def test_fp16_overflow_does_not_count_as_optimizer_step():
    assert not _optimizer_step_succeeded(
        use_fp16=True, scale_before=65536.0, scale_after=32768.0
    )
    assert _optimizer_step_succeeded(
        use_fp16=True, scale_before=32768.0, scale_after=32768.0
    )
    assert _optimizer_step_succeeded(
        use_fp16=False, scale_before=1.0, scale_after=1.0
    )


def test_resume_metadata_captures_full_config_and_cache_identity():
    config = SDLoRAConfig()
    cache = {
        "metadata": {"dataset_fingerprint": "data-fingerprint"},
        "latents": __import__("torch").zeros(5, 4, 32, 32),
    }
    metadata = _build_checkpoint_config(config, cache)
    assert metadata["learning_rate"] == config.learning_rate
    assert metadata["batch_size"] == config.batch_size
    assert metadata["dataset_fingerprint"] == "data-fingerprint"
    assert metadata["cache_sample_count"] == 5


def test_resume_rejects_any_training_config_change():
    config = SDLoRAConfig()
    cache = {
        "metadata": {"dataset_fingerprint": "data-fingerprint"},
        "latents": __import__("torch").zeros(5, 4, 32, 32),
    }
    expected = _build_checkpoint_config(config, cache)
    checkpoint = {"checkpoint_version": 3, "config": dict(expected)}
    _validate_resume_checkpoint(checkpoint, expected)

    checkpoint["config"]["learning_rate"] = 2e-4
    with pytest.raises(ValueError, match="learning_rate"):
        _validate_resume_checkpoint(checkpoint, expected)


def test_resume_rejects_old_checkpoint_version():
    with pytest.raises(ValueError, match="checkpoint version"):
        _validate_resume_checkpoint(
            {"checkpoint_version": 2, "config": {}}, {"rank": 4}
        )
