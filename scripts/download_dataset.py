from datasets import load_dataset
from pathlib import Path

OUTPUT = Path("data/raw/tinystories")
OUTPUT.mkdir(parents=True, exist_ok=True)

print("Downloading TinyStories...")

dataset = load_dataset(
    "roneneldan/TinyStories",
)

for split in dataset:
    output_path = OUTPUT / f"{split}.txt"

    print(f"Writing {split}...")

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for example in dataset[split]:
            file.write(example["text"])
            file.write("\n\n")

    print(f"Saved: {output_path}")

print("Download complete!")
