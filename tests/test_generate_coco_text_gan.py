from __future__ import annotations

import torch
import pytest

from scripts.generate_coco_text_gan import (
    generate_images,
    load_generator_checkpoint,
)
from src.models.coco_text_gan_v2 import COCOTextGANGeneratorV2


def _signature() -> dict:
    return {
        "architecture": "baseline",
        "latent_dim": 4,
        "text_embedding_dim": 8,
        "image_size": 64,
        "base_channels": 2,
        "text_model_name": "test/clip",
        "max_caption_length": 8,
    }


def _checkpoint(path, *, format_version: int = 1) -> None:
    generator = COCOTextGANGeneratorV2(
        latent_dim=4,
        text_embedding_dim=8,
        image_size=64,
        base_channels=2,
    )
    torch.save(
        {
            "format_version": format_version,
            "architecture": "baseline",
            "global_step": 12,
            "signature": _signature(),
            "ema_generator_state_dict": generator.state_dict(),
        },
        path,
    )


def test_load_generator_checkpoint_restores_ema_generator(tmp_path) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    _checkpoint(checkpoint_path)

    generator, signature, step = load_generator_checkpoint(checkpoint_path, torch.device("cpu"))

    assert signature == _signature()
    assert step == 12
    assert generator.training is False
    assert all(not parameter.requires_grad for parameter in generator.parameters())

    noise = torch.randn(1, 4)
    text = torch.randn(1, 8)
    with torch.inference_mode():
        image = generator(noise, text)
    assert image.shape == (1, 3, 64, 64)


def test_load_generator_checkpoint_rejects_unsupported_format(tmp_path) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    _checkpoint(checkpoint_path, format_version=99)

    with pytest.raises(ValueError, match="Unsupported"):
        load_generator_checkpoint(checkpoint_path, torch.device("cpu"))


def test_generate_images_saves_one_image_per_prompt_sample(tmp_path) -> None:
    generator = COCOTextGANGeneratorV2(
        latent_dim=4,
        text_embedding_dim=8,
        image_size=64,
        base_channels=2,
    ).eval()
    text_features = torch.randn(2, 8)
    output_dir = tmp_path / "generated"

    records = generate_images(
        generator,
        text_features,
        ["a red bus", "a dog on grass"],
        samples_per_prompt=2,
        seed=7,
        output_dir=output_dir,
        device=torch.device("cpu"),
    )

    assert len(records) == 4
    assert len(list(output_dir.glob("*.png"))) == 4
    assert {record["prompt"] for record in records} == {
        "a red bus",
        "a dog on grass",
    }


def test_generate_images_does_not_overwrite_existing_output_directory(tmp_path) -> None:
    generator = COCOTextGANGeneratorV2(
        latent_dim=4,
        text_embedding_dim=8,
        image_size=64,
        base_channels=2,
    ).eval()
    output_dir = tmp_path / "existing"
    output_dir.mkdir()

    with pytest.raises(FileExistsError):
        generate_images(
            generator,
            torch.randn(1, 8),
            ["a red bus"],
            samples_per_prompt=1,
            seed=7,
            output_dir=output_dir,
            device=torch.device("cpu"),
        )
