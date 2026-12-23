from dataclasses import dataclass

@dataclass
class NyxConfig:
    vocab_size: int

    embedding_dim: int = 256
    num_heads: int = 4
    num_layers: int = 4
    context_length: int = 512

    feedforward_dim: int = 1024
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("Vocabulary size must be positive.")

        if self.embedding_dim <= 0:
            raise ValueError("Embedding dimension must be positive.")

        if self.num_heads <= 0:
            raise ValueError("Number of attention heads must be positive.")

        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("Embedding dimension must be divisible by number of heads.")

        if self.num_layers <= 0:
            raise ValueError("Number of layers must be positive.")

        if self.context_length <= 0:
            raise ValueError("Context length must be positive.")

        if self.feedforward_dim <= 0:
            raise ValueError("Feedforward dimension must be positive.")

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("Dropout must be between 0 and 1.")
