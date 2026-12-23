import pytest
import torch

from src.data import LanguageDataset, split_corpus

def test_dataset_training_pair():
    dataset = LanguageDataset(
        tokens=[1, 2, 3, 4, 5],
        sequence_length=3,
    )

    inputs, targets = dataset[0]

    assert inputs.tolist() == [1, 2, 3]
    assert targets.tolist() == [2, 3, 4]

def test_dataset_length():
    dataset = LanguageDataset(
        tokens=[1, 2, 3, 4, 5],
        sequence_length=3,
    )

    assert len(dataset) == 2

def test_dataset_tensor_typs():
    dataset = LanguageDataset(
        tokens=[1, 2, 3, 4],
        sequence_length=2,
    )

    inputs, targets = dataset[0]

    assert inputs.dtype == torch.long
    assert targets.dtype == torch.long

def test_invalide_sequence_length():
    with pytest.raises(ValueError):
        LanguageDataset([1, 2, 3], 0)

def test_sequence_too_short():
    with pytest.raises(ValueError):
        LanguageDataset([1, 2], 3)

def test_invalid_index():
    dataset = LanguageDataset([1, 2, 3, 4 ], 2)

    with pytest.raises(IndexError):
        dataset[10]

def test_corpus_split():
    text = "abcdefghij"

    train, validation = split_corpus(text, 0.2)

    assert train == "abcdefgh"
    assert validation == "ij"
    assert len(train) == 8
    assert len(validation) == 2

def test_invalid_validation_ratio():
    with pytest.raises(ValueError):
        split_corpus("hello world", 1.0)
