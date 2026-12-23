
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


class InstructionDataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        tokenizer,
        sequence_length: int = 256,
    ) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2.")

        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.examples: list[tuple[list[int], list[int]]] = []

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    example = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON on line {line_number}"
                    ) from error

                prompt = example.get("prompt", "").strip()
                response = example.get("response", "").strip()

                if not prompt or not response:
                    continue

                prompt_ids = tokenizer.encode(prompt)
                response_ids = tokenizer.encode(response)

                if not response_ids:
                    continue

                # Reserve room for BOS and EOS.
                response_ids = response_ids[:sequence_length - 1]

                prompt_budget = (
                    sequence_length - 1 - len(response_ids)
                )

                # Preserve the most recent prompt tokens.
                prompt_ids = prompt_ids[-prompt_budget:] if prompt_budget else []

                self.examples.append((prompt_ids, response_ids))

        if not self.examples:
            raise ValueError("No valid instruction examples found.")

        print(f"Loaded {len(self.examples):,} instruction examples.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        prompt_ids, response_ids = self.examples[index]

        sequence = [
            self.tokenizer.bos_token_id,
            *prompt_ids,
            *response_ids,
            self.tokenizer.eos_token_id,
        ]

        answer_start = 1 + len(prompt_ids)

        # Inputs and targets are shifted by one token.
        inputs = sequence[:-1]
        targets = sequence[1:]

        # Only train on assistant response tokens and EOS.
        masked_targets = [
            token if index >= answer_start - 1 else -100
            for index, token in enumerate(targets)
        ]

        padding_length = self.sequence_length - len(inputs)

        inputs.extend(
            [self.tokenizer.pad_token_id] * padding_length
        )

        masked_targets.extend([-100] * padding_length)

        return (
            torch.tensor(inputs, dtype=torch.long),
            torch.tensor(masked_targets, dtype=torch.long),
        )
