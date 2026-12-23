from torch import nn

from src.model.attention import CasualSelfAttention
from src.model.feedforward import FeedForward

class TransformerBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        feedforward_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.feedforward_norm = nn.LayerNorm(embedding_dim)

        self.attention = CasualSelfAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.feedforward = FeedForward(
            embedding_dim=embedding_dim,
            hidden_dim=feedforward_dim,
            dropout=dropout,
        )

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feedforward(self.feedforward_norm(x))

        return x
