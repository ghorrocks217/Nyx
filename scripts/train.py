
import random
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data import LanguageDataset, load_corpus
from src.model import Nyx, NyxConfig
from src.tokenizer import BpeTokenizer
from src.training import Trainer, TrainingConfig


TRAIN_PATH = Path("data/raw/tinystories/train_large.txt")
VALIDATION_PATH = Path("data/raw/tinystories/validation_large.txt")
TOKENIZER_PATH = Path("data/processed/tokenizer.json")


def encode_corpus(text: str, tokenizer: BpeTokenizer) -> list[int]:
    """Encode individual stories with BOS and EOS boundaries."""

    documents = re.split(r"\n\s*\n", text.strip())
    tokens: list[int] = []

    for document in documents:
        document = document.strip()

        if not document:
            continue

        tokens.extend(tokenizer.encode_document(document))

    return tokens


def main() -> None:
    training_config_seed = 42

    random.seed(training_config_seed)
    torch.manual_seed(training_config_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training_config_seed)

    print("=" * 50)
    print("             NYX BPE TRAINING")
    print("=" * 50)

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}\n"
            "Run python -m scripts.train_tokenizer first."
        )

    print("\nLoading BPE tokenizer...")
    tokenizer = BpeTokenizer.load(TOKENIZER_PATH)

    print(f"Vocabulary size: {tokenizer.vocab_size:,}")

    print("\nLoading training data...")

    train_text = load_corpus(str(TRAIN_PATH))
    validation_text = load_corpus(str(VALIDATION_PATH))

    print(f"Training characters: {len(train_text):,}")
    print(f"Validation characters: {len(validation_text):,}")

    print("\nEncoding training stories...")

    train_tokens = encode_corpus(train_text, tokenizer)
    validation_tokens = encode_corpus(validation_text, tokenizer)

    print(f"Training tokens: {len(train_tokens):,}")
    print(f"Validation tokens: {len(validation_tokens):,}")

    sequence_length = 256

    model_config = NyxConfig(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=256,
        num_heads=4,
        num_layers=4,
        context_length=sequence_length,
        feedforward_dim=1024,
        dropout=0.1,
    )

    train_dataset = LanguageDataset(
        train_tokens,
        sequence_length,
        stride=sequence_length,
    )

    validation_dataset = LanguageDataset(
        validation_tokens,
        sequence_length,
        stride=sequence_length,
    )

    sequence_length = 256


    training_config = TrainingConfig(
        batch_size=16,
        epochs=15,
        learning_rate=3e-4,
        min_learning_rate=1e-5,
        weight_decay=0.01,
        scheduler_factor=0.5,
        scheduler_patience=2,
        gradient_clip=1.0,
        validation_interval=1,
        log_interval=100,
        checkpoint_dir="checkpoints/bpe_v3",
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=training_config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=training_config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"\nTraining examples: {len(train_dataset):,}")
    print(f"Validation examples: {len(validation_dataset):,}")
    print(f"Training batches: {len(train_loader):,}")

    print("\nInitializing Nyx...")

    model = Nyx(model_config)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Model parameters: {parameter_count:,}")

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        config=training_config,
    )

    trainer.fit()


if __name__ == "__main__":
    main()
