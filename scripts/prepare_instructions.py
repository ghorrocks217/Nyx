
import json
from pathlib import Path

from datasets import load_dataset


OUTPUT_DIR = Path("data/processed")

DATASET_NAME = "databricks/databricks-dolly-15k"


def save_jsonl(rows, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            instruction = (row.get("instruction") or "").strip()
            response = (row.get("response") or "").strip()
            context = (row.get("context") or "").strip()

            if not instruction or not response:
                continue

            prompt = f"User: {instruction}"

            if context:
                prompt += f"\nContext: {context}"

            prompt += "\nAssistant:"

            example = {
                "prompt": prompt,
                "response": response,
            }

            file.write(json.dumps(example, ensure_ascii=False) + "\n")
            count += 1

    return count


def main() -> None:
    print("Downloading instruction dataset...")

    dataset = load_dataset(DATASET_NAME, split="train")

    print(f"Downloaded {len(dataset):,} examples.")

    split = dataset.train_test_split(
        test_size=0.1,
        seed=42,
    )

    train_count = save_jsonl(
        split["train"],
        OUTPUT_DIR / "instructions_train.jsonl",
    )

    validation_count = save_jsonl(
        split["test"],
        OUTPUT_DIR / "instructions_validation.jsonl",
    )

    print("\nDataset preparation complete.")
    print(f"Training examples: {train_count:,}")
    print(f"Validation examples: {validation_count:,}")


if __name__ == "__main__":
    main()
