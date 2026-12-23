from __future__ import annotations

from codecs import charmap_build
import json
from multiprocessing import Value
from operator import index
from pathlib import Path
import token

class CharacterTokenizer:
    UNK_TOKEN = "<unk>"
    FORMAT_VERSION = 1

    def __init__(self, vocabulary: list[str]) -> None:
        if len(vocabulary) != len(set(vocabulary)):
            raise ValueError("Vocabulary contains duplicate tokens.")

        if self.UNK_TOKEN in vocabulary:
            raise ValueError("Vocabulary contains a reserved token.")

        self.vocabulary = [self.UNK_TOKEN, *vocabulary]

        self.token_to_id = {
            token: index
            for index, token in enumerate(self.vocabulary)
        }

        self.id_to_token = {
            index: token
            for index, token, in enumerate(self.vocabulary)
        }

        self.unk_id = self.token_to_id[self.UNK_TOKEN]

    @classmethod
    def from_text(cls, text: str) -> CharacterTokenizer:
        if not text:
            raise ValueError("Cannot build vocabulary from empty text.")

        vocabulary = sorted(set(text))

        return cls(vocabulary)

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    def encode(self, text: str) -> list[int]:
        return [
            self.token_to_id.get(character, self.unk_id)
            for character in text
        ]

    def decode(self, token_ids: list[int]) -> str:
        characters = []

        for token_id in token_ids:
            if token_id not in self.id_to_token:
                raise ValueError(f"Invalid token ID: {token_id}")

            token = self.id_to_token[token_id]

            if token == self.UNK_TOKEN:
                characters.append("\uFFFD")
            else:
                characters.append(token)

        return "".join(characters)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "format_version": self.FORMAT_VERSION,
            "vocabulary": self.vocabulary[1:],
        }

        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path:str | Path) -> CharacterTokenizer:
        path = Path(path)

        data = json.loads(path.read_text(encoding="utf-8"))

        if data.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported tokenizer format version.")

        return cls(data["vocabulary"])
