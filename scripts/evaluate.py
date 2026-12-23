
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import LanguageDataset, load_corpus
from src.inference import TextGenerator
from src.model import Nyx, NyxConfig
from src.tokenizer import BpeTokenizer
from src.training.checkpoint import load_checkpoint

TOKENIZER_PATH = Path("data/processed/tokenizer.json")
CHECKPOINT_PATH = Path("checkpoints/bpe_v2/best.pt")

TRAIN_PATH = Path("data/raw/tinystories/train_large.txt")
VALIDATION_PATH = Path("data/raw/tinystories/validation_large.txt")

SEQUENCE_LENGTH = 256
BATCH_SIZE = 16

TEST_PROMPTS = [
    "Once upon a time,",
    "There was a little girl who",
    "One day, a young boy",
    "The little dog wanted to",
    "Once there was a magical forest",
]


def encode_corpus(text: str, tokenizer: BpeTokenizer) -> list[int]:
    """Encode stories with document boundary tokens."""

    documents = re.split(r"\n\s*\n", text.strip())
    tokens: list[int] = []

    for document in documents:
        document = document.strip()

        if document:
            tokens.extend(tokenizer.encode_document(document))

    return tokens


def calculate_metrics(
    model: Nyx,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Calculate average token loss and perplexity."""

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            )

            total_loss += loss.item()
            total_tokens += targets.numel()

    if total_tokens == 0:
        raise ValueError("Evaluation dataset is empty.")

    average_loss = total_loss / total_tokens
    perplexity = math.exp(min(average_loss, 80))

    return average_loss, perplexity


def main() -> None:
    print("=" * 55)
    print("                 NYX EVALUATION")
    print("=" * 55)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("\nLoading tokenizer...")

    tokenizer = BpeTokenizer.load(TOKENIZER_PATH)

    print(f"Vocabulary size: {tokenizer.vocab_size:,}")

    print("\nLoading datasets...")

    train_text = load_corpus(str(TRAIN_PATH))
    validation_text = load_corpus(str(VALIDATION_PATH))

    train_tokens = encode_corpus(train_text, tokenizer)
    validation_tokens = encode_corpus(validation_text, tokenizer)

    print(f"Training tokens: {len(train_tokens):,}")
    print(f"Validation tokens: {len(validation_tokens):,}")

    train_dataset = LanguageDataset(
        train_tokens,
        SEQUENCE_LENGTH,
        stride=SEQUENCE_LENGTH,
    )

    validation_dataset = LanguageDataset(
        validation_tokens,
        SEQUENCE_LENGTH,
        stride=SEQUENCE_LENGTH,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print("\nInitializing model...")

    config = NyxConfig(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=256,
        num_heads=4,
        num_layers=4,
        context_length=SEQUENCE_LENGTH,
        feedforward_dim=1024,
        dropout=0.1,
    )

    model = Nyx(config).to(device)

    checkpoint = load_checkpoint(
        CHECKPOINT_PATH,
        model,
        device=device,
    )

    model.eval()

    print(f"Checkpoint epoch: {checkpoint['epoch']}")

    print("\nCalculating metrics...")

    train_loss, train_perplexity = calculate_metrics(
        model,
        train_loader,
        device,
    )

    validation_loss, validation_perplexity = calculate_metrics(
        model,
        validation_loader,
        device,
    )

    print("\n" + "=" * 55)
    print("                 EVALUATION RESULTS")
    print("=" * 55)

    print(f"\n{'Metric':<25}{'Training':>14}{'Validation':>14}")
    print("-" * 53)

    print(
        f"{'Cross-entropy loss':<25}"
        f"{train_loss:>14.4f}"
        f"{validation_loss:>14.4f}"
    )

    print(
        f"{'Perplexity':<25}"
        f"{train_perplexity:>14.2f}"
        f"{validation_perplexity:>14.2f}"
    )

    print("\n" + "=" * 55)
    print("                 GENERATION TESTS")
    print("=" * 55)

    generator = TextGenerator(
        model=model,
        tokenizer=tokenizer,
        device=device,
    )

    for prompt in TEST_PROMPTS:
        response = generator.generate(
            prompt=prompt,
            max_new_tokens=100,
            temperature=0.7,
            top_k=40,
            top_p=0.9,
        )

        print(f"\nPrompt: {prompt}")
        print(f"Nyx:    {response}")
        print("-" * 55)

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
