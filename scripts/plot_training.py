
import json
from pathlib import Path

import matplotlib.pyplot as plt


HISTORY_PATH = Path("checkpoints/bpe_v3/history.json")
OUTPUT_PATH = Path("checkpoints/bpe_v3/training_curves.png")


def main() -> None:
    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            f"Training history not found: {HISTORY_PATH}"
        )

    history = json.loads(
        HISTORY_PATH.read_text(encoding="utf-8")
    )

    if not history:
        raise ValueError("Training history is empty.")

    epochs = [entry["epoch"] for entry in history]
    training_losses = [
        entry["training_loss"] for entry in history
    ]

    validation_points = [
        (entry["epoch"], entry["validation_loss"])
        for entry in history
        if entry["validation_loss"] is not None
    ]

    validation_epochs = [point[0] for point in validation_points]
    validation_losses = [point[1] for point in validation_points]

    learning_rates = [
        entry["learning_rate"] for entry in history
    ]

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(10, 8),
        sharex=True,
    )

    axes[0].plot(
        epochs,
        training_losses,
        marker="o",
        label="Training loss",
    )

    axes[0].plot(
        validation_epochs,
        validation_losses,
        marker="o",
        label="Validation loss",
    )

    axes[0].set_title("Nyx Training Progress")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(
        epochs,
        learning_rates,
        marker="o",
        label="Learning rate",
    )

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Learning rate")
    axes[1].set_yscale("log")
    axes[1].legend()
    axes[1].grid(True)

    figure.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=150)

    print(f"Training graph saved to {OUTPUT_PATH}")

    plt.show()


if __name__ == "__main__":
    main()
