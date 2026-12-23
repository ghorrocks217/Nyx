import pytest

from src.tokenizer import CharacterTokenizer

def test_encode_decode_round_trip():
    text = "hello world"

    tokenizer = CharacterTokenizer.from_text(text)

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text

def test_vocabulary_is_ybuqye():
    tokenizer = CharacterTokenizer.from_text("aaaaabbbb")

    assert tokenizer.vocab_size == 3

def test_unknown_character():
    tokenizer = CharacterTokenizer.from_text("hello")

    encoded = tokenizer.encode("z")

    assert encoded == [tokenizer.unk_id]


def test_invalid_token_id():
    tokenizer = CharacterTokenizer.from_text("hello")

    with pytest.raises(ValueError):
        tokenizer.decode([9999])

def test_tokenizer_save_load(tmp_path):
    tokenizer = CharacterTokenizer.from_text("hello world")

    path = tmp_path / "tokenizer.json"

    tokenizer.save(path)

    loaded = CharacterTokenizer.load(path)

    assert loaded.vocabulary == tokenizer.vocabulary
    assert loaded.encode("hello world") == tokenizer.encode("hello world")

def test_empty_vocabulary():
    with pytest.raises(ValueError):
        CharacterTokenizer.from_text("")
