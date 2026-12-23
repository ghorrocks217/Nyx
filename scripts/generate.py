
import torch

from src.inference import TextGenerator
from src.model import Nyx, NyxConfig
from src.tokenizer import BpeTokenizer
from src.training.checkpoint import load_checkpoint


CHECKPOINT_PATH = "checkpoints/bpe/best.pt"
TOKENIZER_PATH = "data/processed/tokenizer.json"


def load_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Loading Nyx on {device}...")

    tokenizer = BpeTokenizer.load(TOKENIZER_PATH)

    config = NyxConfig(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=256,
        num_heads=4,
        num_layers=4,
        context_length=256,
        feedforward_dim=1024,
        dropout=0.1,
    )

    model = Nyx(config)

    checkpoint = load_checkpoint(
        CHECKPOINT_PATH,
        model,
        device=device,
    )

    print(
        f"Loaded checkpoint from epoch "
        f"{checkpoint['epoch']}"
    )

    return TextGenerator(
        model=model,
        tokenizer=tokenizer,
        device=device,
    )


def main() -> None:
    print("=" * 45)
    print("              NYX GENERATION")
    print("=" * 45)

    generator = load_model()

    print("\nNyx is ready.")
    print("Type /exit to quit.")
    print("Type /clear to clear the terminal.\n")

    while True:
        try:
            prompt = input("You: ").strip()

            if not prompt:
                continue

            if prompt.lower() == "/exit":
                break

            if prompt.lower() == "/clear":
                print("\033[2J\033[H", end="")
                continue

            response = generator.generate(
                prompt=prompt,
                max_new_tokens=200,
                temperature=0.8,
                top_k=50,
                top_p=0.9,
            )

            print(f"\nNyx: {response}\n")

        except KeyboardInterrupt:
            print("\nExiting Nyx.")
            break

        except Exception as error:
            print(f"\nGeneration error: {error}\n")


if __name__ == "__main__":
    main()
