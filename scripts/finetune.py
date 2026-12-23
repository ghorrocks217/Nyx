
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.instruction_dataset import InstructionDataset
from src.model import Nyx, NyxConfig
from src.tokenizer import BpeTokenizer
from src.training import Trainer, TrainingConfig
from src.training.checkpoint import load_checkpoint


TOKENIZER_PATH = Path("data/processed/tokenizer.json")
BASE_CHECKPOINT = Path("checkpoints/bpe_v4/best.pt")
TRAIN_PATH = Path("data/processed/instructions_train.jsonl")
VALIDATION_PATH = Path("data/processed/instructions_validation.jsonl")


def main() -> None:
    random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    print("=" * 50)
    print("             NYX INSTRUCTION TUNING")
    print("=" * 50)

    for path in (
        TOKENIZER_PATH,
        BASE_CHECKPOINT,
        TRAIN_PATH,
        VALIDATION_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("\nLoading tokenizer...")
    tokenizer = BpeTokenizer.load(TOKENIZER_PATH)

    print(f"Vocabulary size: {tokenizer.vocab_size:,}")

    sequence_length = 256

    print("\nLoading instruction datasets...")

    train_dataset = InstructionDataset(
        TRAIN_PATH,
        tokenizer,
        sequence_length,
    )

    validation_dataset = InstructionDataset(
        VALIDATION_PATH,
        tokenizer,
        sequence_length,
    )

    training_config = TrainingConfig(
        batch_size=8,
        epochs=10,
        learning_rate=2e-5,
        min_learning_rate=5e-6,
        weight_decay=0.01,
        scheduler_factor=0.5,
        scheduler_patience=2,
        gradient_clip=1.0,
        validation_interval=1,
        log_interval=100,
        checkpoint_dir="checkpoints/sft_v3",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=training_config.num_workers,
        pin_memory=device.type == "cuda",
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=training_config.num_workers,
        pin_memory=device.type == "cuda",
    )

    model_config = NyxConfig(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=256,
        num_heads=4,
        num_layers=4,
        context_length=sequence_length,
        feedforward_dim=1024,
        dropout=0.1,
    )

    print("\nInitializing Nyx...")
    model = Nyx(model_config).to(device)

    print("\nLoading pretrained bpe_v4 checkpoint...")

    checkpoint = load_checkpoint(
        BASE_CHECKPOINT,
        model,
        device=device,
    )

    print(f"Loaded pretrained epoch: {checkpoint['epoch']}")

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        config=training_config,
    )

    trainer.fit()

    print("\nInstruction tuning complete.")
    print("Checkpoint directory: checkpoints/sft_v3")


if __name__ == "__main__":
    main()
