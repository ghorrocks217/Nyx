import torch
from torch import nn

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int,) -> None:
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids)

class PositionalEmbedding(nn.Module):
    def __init__(self, context_length: int, embedding_dim: int) -> None:
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=context_length,
            embedding_dim=embedding_dim,
        )
    def forward(self, sequence_length: int) -> torch.Tensor:
        positions = torch.arange(
            sequence_length,
            device=self.embedding.weight.device,
        )

        return self.embedding(positions)
