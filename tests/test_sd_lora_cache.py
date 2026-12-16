import torch
import pytest

from src.training.sd_lora_cache import cache_metadata_matches, load_sd_lora_cache


def _metadata():
    return {
        "cache_version": 2,
        "model_id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "model_revision": None,
        "resolution": 256,
        "dataset_fingerprint": "abc123",
        "sample_count": 2,
    }


def test_cache_metadata_requires_all_experiment_identity_fields():
    metadata = _metadata()
    assert cache_metadata_matches(
        metadata,
        model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        model_revision=None,
        resolution=256,
        dataset_fingerprint="abc123",
        sample_count=2,
    )
    assert not cache_metadata_matches(
        metadata,
        model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        model_revision="some-commit",
        resolution=256,
        dataset_fingerprint="abc123",
        sample_count=2,
    )


def test_cache_loader_accepts_valid_cpu_cache(tmp_path):
    path = tmp_path / "cache.pt"
    torch.save(
        {
            "metadata": _metadata(),
            "latents": torch.zeros(2, 4, 32, 32, dtype=torch.float16),
            "prompt_embeds": torch.zeros(2, 77, 768, dtype=torch.float16),
            "captions": ["one", "two"],
            "image_ids": [1, 2],
        },
        path,
    )
    payload = load_sd_lora_cache(path)
    assert payload["latents"].shape == (2, 4, 32, 32)
    assert payload["prompt_embeds"].shape == (2, 77, 768)


def test_cache_loader_rejects_mismatched_rows(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save(
        {
            "metadata": _metadata(),
            "latents": torch.zeros(2, 4, 32, 32),
            "prompt_embeds": torch.zeros(2, 77, 768),
            "captions": ["one"],
            "image_ids": [1, 2],
        },
        path,
    )
    with pytest.raises(ValueError, match="row counts"):
        load_sd_lora_cache(path)


def test_cache_loader_rejects_non_finite_tensors(tmp_path):
    path = tmp_path / "nan.pt"
    latents = torch.zeros(2, 4, 32, 32)
    latents[0, 0, 0, 0] = float("nan")
    torch.save(
        {
            "metadata": _metadata(),
            "latents": latents,
            "prompt_embeds": torch.zeros(2, 77, 768),
            "captions": ["one", "two"],
            "image_ids": [1, 2],
        },
        path,
    )
    with pytest.raises(ValueError, match="non-finite"):
        load_sd_lora_cache(path)


def test_cache_metadata_rejects_other_dataset_or_sample_count():
    metadata = _metadata()
    assert not cache_metadata_matches(
        metadata,
        model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        model_revision=None,
        resolution=256,
        dataset_fingerprint="different-data",
        sample_count=2,
    )
    assert not cache_metadata_matches(
        metadata,
        model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        model_revision=None,
        resolution=256,
        dataset_fingerprint="abc123",
        sample_count=3,
    )


def test_cache_loader_rejects_wrong_metadata_sample_count(tmp_path):
    path = tmp_path / "wrong_count.pt"
    payload = {
        "metadata": _metadata(),
        "latents": torch.zeros(2, 4, 32, 32),
        "prompt_embeds": torch.zeros(2, 77, 768),
        "captions": ["one", "two"],
        "image_ids": [1, 2],
    }
    payload["metadata"]["sample_count"] = 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match="sample_count"):
        load_sd_lora_cache(path)
