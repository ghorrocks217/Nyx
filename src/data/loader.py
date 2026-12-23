
"""Corpus loading and splitting utilities."""

from pathlib import Path


def load_corpus(path: str | Path) -> str:
    """Load a UTF-8 text corpus."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Corpus not found: {path}")

    text = path.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError("Corpus is empty.")

    return text


def split_corpus(
    text: str,
    validation_ratio: float = 0.1,
) -> tuple[str, str]:
    """Split a corpus into training and validation text."""

    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("Validation ratio must be between 0 and 1.")

    split_index = round(len(text) * (1.0 - validation_ratio))

    train_text = text[:split_index]
    validation_text = text[split_index:]

    if not train_text or not validation_text:
        raise ValueError("Corpus is too small to split.")

    return train_text, validation_text
