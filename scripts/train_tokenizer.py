
from pathlib import Path

from src.tokenizer import BpeTokenizer


CORPUS_PATH = Path("data/raw/tinystories/train_large.txt")
TOKENIZER_PATH = Path("data/processed/tokenizer.json")

VOCAB_SIZE = 4096
MIN_FREQUENCY = 2


def main() -> None:
    print("=" * 50)
    print("NYX BPE TOKENIZER TRAINING")
    print("=" * 50)

    tokenizer = BpeTokenizer.train(
        corpus_path=CORPUS_PATH,
        output_path=TOKENIZER_PATH,
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
    )

    print("\nTokenizer information:")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"PAD token ID: {tokenizer.pad_token_id}")
    print(f"UNK token ID: {tokenizer.unk_token_id}")
    print(f"BOS token ID: {tokenizer.bos_token_id}")
    print(f"EOS token ID: {tokenizer.eos_token_id}")

    examples = [
        "Hello, world!",
        "Nyx is learning how to understand language.",
        "Byte-Pair Encoding is pretty interesting.",
    ]

    print("\nEncoding examples:")

    for text in examples:
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)

        print(f"\nOriginal: {text}")
        print(f"Tokens:   {encoded}")
        print(f"Decoded:  {decoded}")
        print(f"Length:   {len(encoded)} tokens")


if __name__ == "__main__":
    main()
