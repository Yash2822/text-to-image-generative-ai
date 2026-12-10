from types import SimpleNamespace

import pytest
import torch

from src.text import tokenizer as tokenizer_module
from src.text.tokenizer import CLIPTextTokenizer, TokenizedText


class FakeCLIPTokenizer:
    model_max_length = 77

    def __call__(
        self,
        texts,
        padding,
        truncation,
        max_length,
        return_tensors,
    ):
        batch_size = len(texts)
        input_ids = torch.zeros((batch_size, max_length), dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)

        for row, text in enumerate(texts):
            # Deterministic fake tokenization: BOS + one token per word + EOS.
            token_count = min(len(text.split()) + 2, max_length)
            input_ids[row, :token_count] = 1
            attention_mask[row, :token_count] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


@pytest.fixture
def tokenizer(monkeypatch):
    monkeypatch.setattr(
        tokenizer_module.CLIPTokenizer,
        "from_pretrained",
        classmethod(lambda cls, model_name: FakeCLIPTokenizer()),
    )
    return CLIPTextTokenizer()


def test_tokenizer_initializes(tokenizer):
    assert tokenizer.model_name == "openai/clip-vit-base-patch32"
    assert tokenizer.max_length == 77


def test_tokenize_returns_expected_type(tokenizer):
    assert isinstance(tokenizer.tokenize(["A red car"]), TokenizedText)


def test_tokenize_returns_tensors(tokenizer):
    result = tokenizer.tokenize(["A red car", "A black motorcycle"])
    assert isinstance(result.input_ids, torch.Tensor)
    assert isinstance(result.attention_mask, torch.Tensor)


def test_tokenize_returns_fixed_length(tokenizer):
    result = tokenizer.tokenize(["A red car", "A black motorcycle"])
    assert result.input_ids.shape == (2, 77)
    assert result.attention_mask.shape == (2, 77)


def test_attention_mask_marks_padding(tokenizer):
    result = tokenizer.tokenize(["A red car"])
    mask = result.attention_mask[0]
    assert mask.shape == (77,)
    assert mask[0].item() == 1
    assert 0 in mask


def test_tokenizer_handles_multiple_texts(tokenizer):
    texts = [
        "A red car",
        "A black motorcycle",
        "A dog running through a park",
    ]
    result = tokenizer.tokenize(texts)
    assert result.input_ids.shape[0] == 3


def test_tokenizer_rejects_empty_text(tokenizer):
    with pytest.raises(ValueError):
        tokenizer.tokenize([""])


def test_tokenizer_truncates_long_text(tokenizer):
    long_text = " ".join(["motorcycle"] * 200)
    result = tokenizer.tokenize([long_text])
    assert result.input_ids.shape == (1, 77)
    assert result.attention_mask.shape == (1, 77)


def test_tokenizer_rejects_empty_batch(tokenizer):
    with pytest.raises(ValueError, match="at least one"):
        tokenizer.tokenize([])


def test_tokenizer_rejects_non_list_batch(tokenizer):
    with pytest.raises(TypeError, match="list"):
        tokenizer.tokenize(("A red car",))


def test_tokenizer_rejects_max_length_above_model_limit(monkeypatch):
    monkeypatch.setattr(
        tokenizer_module.CLIPTokenizer,
        "from_pretrained",
        classmethod(lambda cls, model_name: FakeCLIPTokenizer()),
    )
    with pytest.raises(ValueError, match="cannot exceed"):
        CLIPTextTokenizer(max_length=78)


def test_tokenizer_rejects_non_integer_max_length(monkeypatch):
    monkeypatch.setattr(
        tokenizer_module.CLIPTokenizer,
        "from_pretrained",
        classmethod(lambda cls, model_name: FakeCLIPTokenizer()),
    )
    with pytest.raises(TypeError, match="integer"):
        CLIPTextTokenizer(max_length=77.5)
