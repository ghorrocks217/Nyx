import torch
from torch import nn

from src.model.config import NyxConfig
from src.model.embeddings import TokenEmbedding, PositionalEmbedding
from src.model.transformer import TransformerBlock


class Nyx(nn.Module):
    def __init__(self, config: NyxConfig) -> None:
        super().__init__()

        self.config = config

        self.token_embedding = TokenEmbedding(
            config.vocab_size,
            config.embedding_dim,
        )

        self.position_embedding = PositionalEmbedding(
            config.context_length,
            config.embedding_dim,
        )

        self.embedding_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim=config.embedding_dim,
                num_heads=config.num_heads,
                feedforward_dim=config.feedforward_dim,
                dropout=config.dropout,
            )
            for _ in range(config.num_layers)
        ])

        self.final_norm = nn.LayerNorm(config.embedding_dim)

        self.output_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError(
                "Input must have shape (batch_size, sequence_length)."
            )

        sequence_length = token_ids.shape[1]

        if sequence_length == 0:
            raise ValueError("Input sequence cannot be empty.")

        if sequence_length > self.config.context_length:
            raise ValueError(
                "Input exceeds the model's context length."
            )

        token_vectors = self.token_embedding(token_ids)

        position_vectors = self.position_embedding(sequence_length)

        x = token_vectors + position_vectors.unsqueeze(0)
        x = self.embedding_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.output_head(x)

        return logits
