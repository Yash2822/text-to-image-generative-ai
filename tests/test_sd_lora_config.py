from pathlib import Path

import pytest
import yaml

from src.training.sd_lora_config import SDLoRAConfig, load_sd_lora_config, override_config


def test_default_config_validates_and_resolves_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config = SDLoRAConfig()
    config.validate()
    assert config.resolved_output_dir() == tmp_path / "sd_lora_runs" / "sd15_coco_lora"
    assert config.resolved_cache_dir() == config.resolved_output_dir() / "cache"


def test_yaml_loader_rejects_unknown_keys(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"rank": 4, "not_a_setting": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown LoRA config keys"):
        load_sd_lora_config(path)


def test_validation_rejects_invalid_training_values():
    with pytest.raises(ValueError, match="resolution"):
        SDLoRAConfig(resolution=250).validate()
    with pytest.raises(ValueError, match="batch_size"):
        SDLoRAConfig(batch_size=0).validate()
    with pytest.raises(ValueError, match="lr_warmup_steps"):
        SDLoRAConfig(lr_warmup_steps=-1).validate()
    with pytest.raises(ValueError, match="experiment_name"):
        SDLoRAConfig(experiment_name="../escape").validate()


def test_override_is_immutable_and_validated():
    original = SDLoRAConfig()
    updated = override_config(original, max_train_steps=50, lr_warmup_steps=10, rank=2)
    assert original.max_train_steps == 2000
    assert updated.max_train_steps == 50
    assert updated.rank == 2
    with pytest.raises(ValueError, match="Unknown LoRA config overrides"):
        override_config(original, unsupported=True)


def test_validation_requires_warmup_to_fit_within_training_steps():
    with pytest.raises(ValueError, match="smaller than max_train_steps"):
        SDLoRAConfig(max_train_steps=10, lr_warmup_steps=10).validate()
    with pytest.raises(ValueError, match="resolution must be an integer"):
        SDLoRAConfig(resolution=256.0).validate()
