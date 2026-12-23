
import torch
from torch import nn

from src.inference.sampling import sample_next_token


class TextGenerator:
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        device: torch.device | str,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)

        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.9,
    ) -> str:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")

        if not prompt:
            raise ValueError("Prompt cannot be empty.")

        if max_new_tokens == 0:
            return ""

        context_length = self.model.config.context_length
        token_ids = self.tokenizer.encode(prompt)

        if not token_ids:
            raise ValueError("Prompt produced no tokens.")

        tokens = torch.tensor(
            [token_ids],
            dtype=torch.long,
            device=self.device,
        )

        generated_ids: list[int] = []

        eos_token_id = getattr(
            self.tokenizer,
            "eos_token_id",
            None,
        )

        forbidden_ids = [
            getattr(self.tokenizer, name, None)
            for name in ("pad_token_id", "bos_token_id")
        ]

        for _ in range(max_new_tokens):
            context = tokens[:, -context_length:]

            logits = self.model(context)
            next_token_logits = logits[:, -1, :].clone()

            # Prevent generation of padding and document-start tokens.
            for token_id in forbidden_ids:
                if token_id is not None:
                    next_token_logits[:, token_id] = float("-inf")

            next_token = sample_next_token(
                next_token_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

            next_id = int(next_token.item())
            generated_ids.append(next_id)

            tokens = torch.cat(
                (tokens, next_token),
                dim=1,
            )

            if eos_token_id is not None and next_id == eos_token_id:
                break

        return self.tokenizer.decode(generated_ids)
