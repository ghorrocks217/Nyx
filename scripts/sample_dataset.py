
from pathlib import Path

DATA_DIR = Path("data/raw/tinystories")

def sample_file(source: Path, destination: Path, target_chars: int) -> None:
    print(f"Sampling {source}...")

    with source.open("r", encoding="utf-8") as file:
        text = file.read(target_chars + 65_536)

    if len(text) <= target_chars:
        sample = text
    else:
        # Prefer ending at a story boundary.
        boundary = text.rfind("\n\n", 0, target_chars)

        if boundary == -1:
            boundary = text.rfind("\n", 0, target_chars)

        if boundary == -1:
            boundary = target_chars

        sample = text[:boundary]

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(sample, encoding="utf-8")

    print(f"Saved {len(sample):,} characters to {destination}")


def main() -> None:
    sample_file(
        DATA_DIR / "train.txt",
        DATA_DIR / "train_large.txt",
        10_000_000,
    )

    sample_file(
        DATA_DIR / "validation.txt",
        DATA_DIR / "validation_large.txt",
        1_000_000,
    )


if __name__ == "__main__":
    main()
