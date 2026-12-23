
import pytest
import torch

from src.model import Nyx, NyxConfig


@pytest.fixture
def config():
    return NyxConfig(
        vocab_size=100,
        embedding_dim=64,
        num_heads=4,
        num_layers=2,
        context_length=32,
        feedforward_dim=128,
        dropout=0.0,
    )


def test_model_output_shape(config):
    model = Nyx(config)

    inputs = torch.randint(0, 100, (2, 16))

    logits = model(inputs)

    assert logits.shape == (2, 16, 100)


def test_model_output_is_finite(config):
    model = Nyx(config)

    inputs = torch.randint(0, 100, (2, 16))

    logits = model(inputs)

    assert torch.isfinite(logits).all()


def test_model_context_limit(config):
    model = Nyx(config)

    inputs = torch.randint(0, 100, (1, 33))

    with pytest.raises(ValueError):
        model(inputs)


def test_model_rejects_wrong_dimensions(config):
    model = Nyx(config)

    inputs = torch.randint(0, 100, (16,))

    with pytest.raises(ValueError):
        model(inputs)


def test_model_rejects_empty_sequence(config):
    model = Nyx(config)

    inputs = torch.empty((1, 0), dtype=torch.long)

    with pytest.raises(ValueError):
        model(inputs)


def test_model_causal_attention(config):
    model = Nyx(config)
    model.eval()

    first = torch.tensor([[1, 2, 3, 4]])
    second = torch.tensor([[1, 2, 3, 9]])

    with torch.no_grad():
        first_logits = model(first)
        second_logits = model(second)

    # Changing a future token must not affect earlier predictions.
    assert torch.allclose(
        first_logits[:, :3],
        second_logits[:, :3],
        atol=1e-6,
    )


def test_model_backward_pass(config):
    model = Nyx(config)

    inputs = torch.randint(0, 100, (2, 16))
    targets = torch.randint(0, 100, (2, 16))

    logits = model(inputs)

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, config.vocab_size),
        targets.reshape(-1),
    )

    loss.backward()

    assert loss.item() > 0

    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None


def test_invalid_model_configuration():
    with pytest.raises(ValueError):
        NyxConfig(
            vocab_size=100,
            embedding_dim=63,
            num_heads=4,
        )
