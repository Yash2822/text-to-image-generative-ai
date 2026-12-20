from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

import src.training.sd_lora_trainer as trainer_module
from src.training.sd_lora_config import SDLoRAConfig


class _FakeDDPMScheduler:
    config = SimpleNamespace(prediction_type="epsilon", num_train_timesteps=1000)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def add_noise(self, latents, noise, timesteps):
        return latents + noise

    def get_velocity(self, latents, noise, timesteps):
        return noise


class _FakeUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Conv2d(4, 4, kernel_size=1, bias=False)
        self.config = SimpleNamespace(cross_attention_dim=768)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def enable_gradient_checkpointing(self):
        return None

    def add_adapter(self, config):
        self.lora = nn.Conv2d(4, 4, kernel_size=1, bias=False)

    def forward(self, sample, timesteps, encoder_hidden_states, return_dict=True):
        conditioning = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        prediction = self.base(sample) + self.lora(sample) * conditioning
        return SimpleNamespace(sample=prediction)


class _FakePipeline:
    @staticmethod
    def save_lora_weights(save_directory, unet_lora_layers, safe_serialization=True):
        path = Path(save_directory) / "pytorch_lora_weights.safetensors"
        torch.save(unet_lora_layers, path)


class _FakeLoraConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _fake_dependencies():
    def get_state_dict(unet):
        return {"lora.weight": unet.lora.weight.detach().clone()}

    def set_state_dict(unet, state_dict, adapter_name="default"):
        unet.load_state_dict(state_dict, strict=False)

    return (
        _FakeDDPMScheduler,
        _FakePipeline,
        _FakeUNet,
        lambda state_dict: state_dict,
        _FakeLoraConfig,
        get_state_dict,
        set_state_dict,
    )


def test_mocked_training_exports_adapter_and_resumes(monkeypatch, tmp_path):
    monkeypatch.setattr(trainer_module, "_require_lora_dependencies", _fake_dependencies)
    config = SDLoRAConfig(
        pretrained_model_id="fake/sd15",
        resolution=64,
        max_train_samples=2,
        batch_size=1,
        max_train_steps=3,
        lr_warmup_steps=2,
        rank=2,
        lora_alpha=2,
        save_every_steps=1,
        mixed_precision="no",
        gradient_checkpointing=False,
        use_xformers_if_available=False,
    )
    cache_payload = {
        "metadata": {
            "model_id": config.pretrained_model_id,
            "model_revision": None,
            "resolution": 64,
            "dataset_fingerprint": "mock-dataset",
            "sample_count": 2,
        },
        "latents": torch.randn(2, 4, 8, 8),
        "prompt_embeds": torch.ones(2, 77, 768),
    }
    output_dir = tmp_path / "run"

    summary = trainer_module.train_sd_lora(
        config=config,
        cache_payload=cache_payload,
        output_dir=output_dir,
        device=torch.device("cpu"),
        resume=False,
    )
    assert summary["global_step"] == 3
    assert (output_dir / "adapter" / "pytorch_lora_weights.safetensors").is_file()
    assert (output_dir / "checkpoint_latest.pt").is_file()

    import csv
    with (output_dir / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        metric_rows = list(csv.DictReader(stream))
    assert len(metric_rows) == 3
    assert float(metric_rows[0]["learning_rate"]) == config.learning_rate * 0.5
    assert float(metric_rows[1]["learning_rate"]) == config.learning_rate

    checkpoint = torch.load(output_dir / "checkpoint_latest.pt", map_location="cpu", weights_only=False)
    assert checkpoint["checkpoint_version"] == 3
    assert checkpoint["global_step"] == 3

    resumed = trainer_module.train_sd_lora(
        config=config,
        cache_payload=cache_payload,
        output_dir=output_dir,
        device=torch.device("cpu"),
        resume=True,
    )
    assert resumed["global_step"] == 3
