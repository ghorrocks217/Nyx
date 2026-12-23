import torch


def apply_temperature(
    logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    return logits / temperature


def apply_top_k(
    logits: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    top_k = min(top_k, logits.size(-1))

    values, _ = torch.topk(logits, top_k, dim=-1)

    threshold = values[..., -1, None]

    return logits.masked_fill(logits < threshold, float("-inf"))


def apply_top_p(
    logits: torch.Tensor,
    top_p: float,
) -> torch.Tensor:
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be between 0 and 1.")

    sorted_logits, sorted_indices = torch.sort(
        logits,
        descending=True,
        dim=-1,
    )

    probabilities = torch.softmax(sorted_logits, dim=-1)

    cumulative_probabilities = torch.cumsum(
        probabilities,
        dim=-1,
    )

    sorted_indices_to_remove = cumulative_probabilities > top_p

    # Preserve the first token that crosses the threshold.
    sorted_indices_to_remove[..., 1:] = (
        sorted_indices_to_remove[..., :-1].clone()
    )

    sorted_indices_to_remove[..., 0] = False

    indices_to_remove = torch.zeros_like(
        logits,
        dtype=torch.bool,
    )

    indices_to_remove.scatter_(
        dim=-1,
        index=sorted_indices,
        src=sorted_indices_to_remove,
    )

    return logits.masked_fill(
        indices_to_remove,
        float("-inf"),
    )


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    if logits.ndim != 2:
        raise ValueError("Logits must have shape (batch, vocabulary).")

    logits = apply_temperature(logits, temperature)

    if top_k is not None:
        logits = apply_top_k(logits, top_k)

    if top_p is not None:
        logits = apply_top_p(logits, top_p)

    probabilities = torch.softmax(logits, dim=-1)

    return torch.multinomial(probabilities, num_samples=1)
