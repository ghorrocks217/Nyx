
import pytest
import torch

from src.inference.sampling import (
    apply_temperature,
    apply_top_k,
    apply_top_p,
    sample_next_token,
)


def test_temperature():
    logits = torch.tensor([[2.0, 4.0]])

    result = apply_temperature(logits, 2.0)

    assert torch.allclose(result, torch.tensor([[1.0, 2.0]]))


def test_invalid_temperature():
    with pytest.raises(ValueError):
        apply_temperature(torch.tensor([[1.0, 2.0]]), 0)


def test_top_k():
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    result = apply_top_k(logits, 2)

    assert torch.isneginf(result[0, 0])
    assert torch.isneginf(result[0, 1])
    assert torch.isfinite(result[0, 2])
    assert torch.isfinite(result[0, 3])


def test_top_p():
    logits = torch.tensor([[10.0, 1.0, 0.5, 0.1]])

    result = apply_top_p(logits, 0.9)

    assert torch.isfinite(result[0, 0])
    assert torch.isneginf(result[0, 1])


def test_sampling_returns_valid_token():
    logits = torch.randn(2, 100)

    result = sample_next_token(
        logits,
        temperature=1.0,
        top_k=10,
        top_p=0.9,
    )

    assert result.shape == (2, 1)
    assert torch.all(result >= 0)
    assert torch.all(result < 100)


def test_invalid_top_p():
    with pytest.raises(ValueError):
        apply_top_p(torch.randn(1, 10), 0)
