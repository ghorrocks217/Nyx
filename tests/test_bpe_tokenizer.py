
from src.tokenizer import BpeTokenizer


def create_tokenizer(tmp_path):
    corpus = tmp_path / "corpus.txt"
    output = tmp_path / "tokenizer.json"

    corpus.write_text(
        (
            "Hello world. This is a tokenizer test. "
            "Hello world. This is another tokenizer test. "
            "Nyx is learning language modeling. "
        ) * 100,
        encoding="utf-8",
    )

    tokenizer = BpeTokenizer.train(
        corpus_path=corpus,
        output_path=output,
        vocab_size=300,
        min_frequency=2,
    )

    return tokenizer, output


def test_encode_returns_token_ids(tmp_path):
    tokenizer, _ = create_tokenizer(tmp_path)

    result = tokenizer.encode("Hello world")

    assert isinstance(result, list)
    assert all(isinstance(token, int) for token in result)


def test_decode_round_trip(tmp_path):
    tokenizer, _ = create_tokenizer(tmp_path)

    text = "Hello world. Nyx is learning."
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_special_tokens_exist(tmp_path):
    tokenizer, _ = create_tokenizer(tmp_path)

    assert tokenizer.pad_token_id >= 0
    assert tokenizer.unk_token_id >= 0
    assert tokenizer.bos_token_id >= 0
    assert tokenizer.eos_token_id >= 0


def test_encode_document_adds_boundaries(tmp_path):
    tokenizer, _ = create_tokenizer(tmp_path)

    encoded = tokenizer.encode_document("Hello world")

    assert encoded[0] == tokenizer.bos_token_id
    assert encoded[-1] == tokenizer.eos_token_id


def test_save_and_load(tmp_path):
    tokenizer, output = create_tokenizer(tmp_path)

    loaded = BpeTokenizer.load(output)

    text = "Hello world"
    assert loaded.encode(text) == tokenizer.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def test_unicode_round_trip(tmp_path):
    tokenizer, _ = create_tokenizer(tmp_path)

    text = "Hello! Café, 世界, Привет!"
    encoded = tokenizer.encode(text)

    assert tokenizer.decode(encoded) == text


def test_empty_string(tmp_path):
    tokenizer, _ = create_tokenizer(tmp_path)

    assert tokenizer.encode("") == []
