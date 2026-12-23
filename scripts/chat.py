
import torch

from src.inference import TextGenerator
from src.model import Nyx, NyxConfig
from src.tokenizer import BpeTokenizer
from src.training.checkpoint import load_checkpoint


CHECKPOINT_PATH = "checkpoints/sft_v2/best.pt"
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

    model = Nyx(config).to(device)

    checkpoint = load_checkpoint(
        CHECKPOINT_PATH,
        model,
        device=device,
    )

    print(f"Loaded SFT checkpoint from epoch {checkpoint['epoch']}")

    return TextGenerator(
        model=model,
        tokenizer=tokenizer,
        device=device,
    )


def main():
    print("=" * 45)
    print("               NYX CHAT")
    print("=" * 45)

    generator = load_model()

    print("\nNyx is ready.")
    print("Type /exit to quit.")
    print("Type /clear to clear the terminal.\n")

    while True:
        try:
            message = input("You: ").strip()

            if not message:
                continue

            if message.lower() == "/exit":
                break

            if message.lower() == "/clear":
                print("\033[2J\033[H", end="")
                continue

            prompt = f"User: {message}\nAssistant:"

            response = generator.generate(
                prompt,
                max_new_tokens=100,
                temperature=0.8,
                top_k=40,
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
