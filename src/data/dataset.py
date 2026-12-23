import torch
from torch.utils.data import Dataset


class LanguageDataset(Dataset):

    def __init__(
        self,
        tokens: list[int],
        sequence_length: int,
        stride: int = 1,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError("Sequence length must be positive.")

        if stride <= 0:
            raise ValueError("Stride must be positive.")

        if len(tokens) <= sequence_length:
            raise ValueError(
                "Token sequence must be longer than sequence_length."
            )

        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.sequence_length = sequence_length
        self.stride = stride

    def __len__(self) -> int:
        available = len(self.tokens) - self.sequence_length

        return (available + self.stride - 1) // self.stride

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError("Dataset index out of range.")

        start = index * self.stride
        end = start + self.sequence_length

        inputs = self.tokens[start:end]
        targets = self.tokens[start + 1:end + 1]

        return inputs, targets
