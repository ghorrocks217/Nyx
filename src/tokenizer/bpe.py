from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


class BpeTokenizer:
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"

    SPECIAL_TOKENS = [
        PAD_TOKEN,
        UNK_TOKEN,
        BOS_TOKEN,
        EOS_TOKEN,
    ]

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

        self.pad_token_id = self._get_token_id(self.PAD_TOKEN)
        self.unk_token_id = self._get_token_id(self.UNK_TOKEN)
        self.bos_token_id = self._get_token_id(self.BOS_TOKEN)
        self.eos_token_id = self._get_token_id(self.EOS_TOKEN)

    @classmethod
    def train(
        cls,
        corpus_path: str | Path,
        output_path: str | Path,
        vocab_size: int = 4096,
        min_frequency: int = 2,
    ) -> "BpeTokenizer":
        """Train a byte-level BPE tokenizer from a text file."""

        corpus_path = Path(corpus_path)
        output_path = Path(output_path)

        if not corpus_path.exists():
            raise FileNotFoundError(f"Corpus not found: {corpus_path}")

        if vocab_size < 260:
            raise ValueError("vocab_size must be at least 260.")

        tokenizer = Tokenizer(
            models.BPE(unk_token=cls.UNK_TOKEN)
        )

        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False
        )
        tokenizer.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=cls.SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )

        print(f"Training BPE tokenizer on {corpus_path}...")

        # Passing a filename lets the library read the corpus
        # without loading the entire file into Python memory.
        tokenizer.train(
            files=[str(corpus_path)],
            trainer=trainer,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(output_path))

        print(f"Tokenizer saved to {output_path}")
        print(f"Vocabulary size: {tokenizer.get_vocab_size()}")

        return cls(tokenizer)

    @classmethod
    def load(cls, path: str | Path) -> "BpeTokenizer":
        """Load a previously trained tokenizer."""

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Tokenizer not found: {path}")

        tokenizer = Tokenizer.from_file(str(path))
        return cls(tokenizer)

    def _get_token_id(self, token: str) -> int:
        token_id = self.tokenizer.token_to_id(token)

        if token_id is None:
            raise ValueError(f"Missing special token: {token}")

        return token_id

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs."""

        return self.tokenizer.encode(text).ids

    def encode_document(self, text: str) -> list[int]:
        """Encode a document with beginning and ending tokens."""

        token_ids = self.encode(text)

        return [
            self.bos_token_id,
            *token_ids,
            self.eos_token_id,
        ]

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Convert token IDs back into text."""

        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def save(self, path: str | Path) -> None:
        """Save the tokenizer to disk."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path))
