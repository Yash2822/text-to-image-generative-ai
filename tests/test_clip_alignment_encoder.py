from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import src.text.clip_alignment_encoder as encoder_module
from src.text.clip_alignment_encoder import CLIPAlignmentEncoder


class FakeTextProjection(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(projection_dim=4, max_position_embeddings=8)
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, input_ids, attention_mask):
        batch = input_ids.shape[0]
        values = torch.arange(1, 5, dtype=torch.float32).repeat(batch, 1)
        return SimpleNamespace(text_embeds=values)


class FakeVisionProjection(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(projection_dim=4, image_size=32)
        self.projection = torch.nn.Linear(3, 4, bias=False)

    def forward(self, pixel_values):
        pooled = pixel_values.mean(dim=(2, 3))
        return SimpleNamespace(image_embeds=self.projection(pooled))


def make_encoder(monkeypatch):
    text = FakeTextProjection()
    vision = FakeVisionProjection()
    monkeypatch.setattr(
        encoder_module,
        "CLIPTextModelWithProjection",
        SimpleNamespace(from_pretrained=lambda name: text),
    )
    monkeypatch.setattr(
        encoder_module,
        "CLIPVisionModelWithProjection",
        SimpleNamespace(from_pretrained=lambda name: vision),
    )
    return CLIPAlignmentEncoder(device="cpu", image_size=32), text, vision


def test_encoder_freezes_both_models(monkeypatch):
    encoder, text, vision = make_encoder(monkeypatch)
    assert text.training is False
    assert vision.training is False
    assert all(not p.requires_grad for p in text.parameters())
    assert all(not p.requires_grad for p in vision.parameters())
    assert encoder.projection_dim == 4


def test_encode_text_returns_normalized_projected_features(monkeypatch):
    encoder, _, _ = make_encoder(monkeypatch)
    tokens = SimpleNamespace(
        input_ids=torch.tensor([[49406, 320, 49407, 0]]),
        attention_mask=torch.tensor([[1, 1, 1, 0]]),
    )
    features = encoder.encode_text(tokens)
    assert features.shape == (1, 4)
    assert torch.allclose(features.norm(dim=-1), torch.ones(1))
    assert not features.requires_grad


def test_encode_images_can_propagate_gradient_to_input(monkeypatch):
    encoder, _, vision = make_encoder(monkeypatch)
    images = torch.rand(2, 3, 64, 64, requires_grad=True)
    features = encoder.encode_images(images, track_input_grad=True)
    assert features.shape == (2, 4)
    assert features.requires_grad
    features[:, 0].sum().backward()
    assert images.grad is not None
    assert torch.isfinite(images.grad).all()
    assert all(p.grad is None for p in vision.parameters())


def test_encode_images_inference_path_has_no_gradient(monkeypatch):
    encoder, _, _ = make_encoder(monkeypatch)
    features = encoder.encode_images(torch.rand(2, 3, 64, 64))
    assert not features.requires_grad


def test_encode_images_rejects_out_of_range_values(monkeypatch):
    encoder, _, _ = make_encoder(monkeypatch)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        encoder.encode_images(torch.full((1, 3, 32, 32), 2.0))


def test_encode_text_rejects_all_padding(monkeypatch):
    encoder, _, _ = make_encoder(monkeypatch)
    tokens = SimpleNamespace(
        input_ids=torch.zeros((1, 4), dtype=torch.long),
        attention_mask=torch.zeros((1, 4), dtype=torch.long),
    )
    with pytest.raises(ValueError, match="at least one"):
        encoder.encode_text(tokens)
