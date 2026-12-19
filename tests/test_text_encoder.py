from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import src.text.clip_encoder as clip_encoder_module
from src.text.clip_encoder import CLIPTextEncoder, TextEmbeddings
from src.text.tokenizer import TokenizedText


class FakeCLIPTextModel(torch.nn.Module):
    """Small offline stand-in for Hugging Face CLIPTextModel."""

    def __init__(self, hidden_size: int = 4, max_length: int = 8) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            max_position_embeddings=max_length,
        )
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.forward_calls = 0
        self.grad_enabled_during_forward: bool | None = None
        self.received_input_ids: torch.Tensor | None = None
        self.received_attention_mask: torch.Tensor | None = None
        self.output_shape_override: tuple[int, ...] | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> SimpleNamespace:
        self.forward_calls += 1
        self.grad_enabled_during_forward = torch.is_grad_enabled()
        self.received_input_ids = input_ids
        self.received_attention_mask = attention_mask

        batch_size, sequence_length = input_ids.shape
        output_shape = self.output_shape_override or (
            batch_size,
            sequence_length,
            self.config.hidden_size,
        )
        hidden_states = torch.zeros(output_shape, device=input_ids.device)
        return SimpleNamespace(last_hidden_state=hidden_states)


def make_tokenized(
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> TokenizedText:
    if input_ids is None:
        input_ids = torch.tensor([[49406, 320, 49407, 0]], dtype=torch.long)
    if attention_mask is None:
        attention_mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.long)
    return TokenizedText(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )


def make_encoder(
    monkeypatch: pytest.MonkeyPatch,
    model: FakeCLIPTextModel | None = None,
) -> tuple[CLIPTextEncoder, FakeCLIPTextModel]:
    fake_model = model or FakeCLIPTextModel()
    monkeypatch.setattr(
        clip_encoder_module,
        "CLIPTextModel",
        SimpleNamespace(from_pretrained=lambda model_name: fake_model),
    )
    return CLIPTextEncoder(), fake_model


def test_encoder_initializes_and_freezes_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, model = make_encoder(monkeypatch)

    assert encoder.model is model
    assert model.training is False
    assert all(not parameter.requires_grad for parameter in model.parameters())


def test_encoder_exposes_model_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, _ = make_encoder(monkeypatch)

    assert encoder.hidden_size == 4
    assert encoder.max_length == 8


def test_encoder_rejects_empty_model_name() -> None:
    with pytest.raises(ValueError, match="model_name"):
        CLIPTextEncoder(model_name="   ")


def test_encoder_rejects_invalid_device() -> None:
    with pytest.raises(ValueError, match="Invalid device"):
        CLIPTextEncoder(device="not-a-real-device")


def test_encoder_rejects_non_tokenized_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, _ = make_encoder(monkeypatch)

    with pytest.raises(TypeError, match="TokenizedText"):
        encoder.encode({"input_ids": torch.ones((1, 4))})  # type: ignore[arg-type]


def test_encoder_rejects_non_tensor_input_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, _ = make_encoder(monkeypatch)
    tokenized = make_tokenized()
    invalid = TokenizedText(
        input_ids=[[1, 2, 3, 4]],  # type: ignore[arg-type]
        attention_mask=tokenized.attention_mask,
    )

    with pytest.raises(TypeError, match="input_ids"):
        encoder.encode(invalid)


def test_encoder_rejects_non_tensor_attention_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, _ = make_encoder(monkeypatch)
    tokenized = make_tokenized()
    invalid = TokenizedText(
        input_ids=tokenized.input_ids,
        attention_mask=[[1, 1, 1, 0]],  # type: ignore[arg-type]
    )

    with pytest.raises(TypeError, match="attention_mask"):
        encoder.encode(invalid)


@pytest.mark.parametrize("invalid_ids", [torch.ones(4), torch.ones((1, 2, 2))])
def test_encoder_rejects_non_2d_input_ids(
    monkeypatch: pytest.MonkeyPatch,
    invalid_ids: torch.Tensor,
) -> None:
    encoder, _ = make_encoder(monkeypatch)
    tokenized = make_tokenized(
        input_ids=invalid_ids,
        attention_mask=torch.ones_like(invalid_ids),
    )

    with pytest.raises(ValueError, match="two-dimensional"):
        encoder.encode(tokenized)


def test_encoder_rejects_non_2d_attention_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, _ = make_encoder(monkeypatch)
    tokenized = make_tokenized(
        input_ids=torch.ones((1, 4), dtype=torch.long),
        attention_mask=torch.ones(4, dtype=torch.long),
    )

    with pytest.raises(ValueError, match="two-dimensional"):
        encoder.encode(tokenized)


def test_encoder_rejects_mismatched_tensor_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, _ = make_encoder(monkeypatch)
    tokenized = make_tokenized(
        input_ids=torch.ones((1, 4), dtype=torch.long),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
    )

    with pytest.raises(ValueError, match="identical shapes"):
        encoder.encode(tokenized)


@pytest.mark.parametrize(
    ("input_ids", "attention_mask"),
    [
        (torch.empty((0, 4), dtype=torch.long), torch.empty((0, 4), dtype=torch.long)),
        (torch.empty((1, 0), dtype=torch.long), torch.empty((1, 0), dtype=torch.long)),
    ],
)
def test_encoder_rejects_empty_batch_or_sequence(
    monkeypatch: pytest.MonkeyPatch,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> None:
    encoder, _ = make_encoder(monkeypatch)

    with pytest.raises(ValueError, match="non-empty"):
        encoder.encode(make_tokenized(input_ids, attention_mask))


def test_encoder_rejects_sequence_longer_than_model_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, _ = make_encoder(monkeypatch)
    input_ids = torch.ones((1, 9), dtype=torch.long)

    with pytest.raises(ValueError, match="exceeds encoder limit"):
        encoder.encode(make_tokenized(input_ids, torch.ones_like(input_ids)))


def test_encoder_rejects_non_integer_input_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, _ = make_encoder(monkeypatch)
    input_ids = torch.ones((1, 4), dtype=torch.float32)

    with pytest.raises(TypeError, match="integer tensor dtype"):
        encoder.encode(make_tokenized(input_ids, torch.ones((1, 4), dtype=torch.long)))


def test_encoder_rejects_invalid_attention_mask_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, _ = make_encoder(monkeypatch)
    attention_mask = torch.ones((1, 4), dtype=torch.float32)

    with pytest.raises(TypeError, match="integer or boolean dtype"):
        encoder.encode(make_tokenized(torch.ones((1, 4), dtype=torch.long), attention_mask))


def test_encoder_returns_token_embeddings_and_attention_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, model = make_encoder(monkeypatch)
    tokenized = make_tokenized()

    result = encoder.encode(tokenized)

    assert isinstance(result, TextEmbeddings)
    assert result.embeddings.shape == (1, 4, encoder.hidden_size)
    assert torch.equal(result.attention_mask, tokenized.attention_mask)
    assert model.forward_calls == 1
    assert model.received_input_ids is not None
    assert model.received_input_ids.dtype == torch.long
    assert model.received_attention_mask is not None
    assert model.received_attention_mask.dtype == torch.long


def test_encoder_runs_forward_without_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder, model = make_encoder(monkeypatch)

    encoder.encode(make_tokenized())

    assert model.grad_enabled_during_forward is False


def test_encoder_rejects_unexpected_model_output_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeCLIPTextModel()
    model.output_shape_override = (1, 4, 3)
    encoder, _ = make_encoder(monkeypatch, model)

    with pytest.raises(RuntimeError, match="expected"):
        encoder.encode(make_tokenized())
