import math

import torch
from torch import nn
from torch._dynamo.guards import _sequence_length

class CasualSelfAttention(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, dropout: float = 0.1,) -> None:
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError("Embedding dimensions must be divisable by number of heads.")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.qkv = nn.Linear(
            embedding_dim,
            embedding_dim * 3,
        )

        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim,
        )

        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            batch_size,
            sequence_length,
            3,
            self.num_heads,
            self.head_dim,
        )

        qkv = qkv.permute(2, 0, 3, 1, 4)

        query, key, value = qkv.unbind(0)

        scores = torch.matmul(
            query,
            key.transpose(-2, -1),
        ) / math.sqrt(self.head_dim)

        casual_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=x.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        scores = scores.masked_fill(
            casual_mask,
            torch.finfo(scores.dtype).min,
        )

        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)

        output = torch.matmul(attention_weights, value)

        output = output.transpose(1, 2).contiguous()

        output = output.reshape(
            batch_size,
            sequence_length,
            self.embedding_dim,
        )

        output = self.output_projection(output)

        return self.output_projection(output)
