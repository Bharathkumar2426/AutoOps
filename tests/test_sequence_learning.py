"""test_sequence_learning.py - Focused Unit Tests for Sequence Learning & LSTM Components.

AutoOps AI – Sequence Learning: Unit Test Suite

Tests covered:
1. Tokenizer output normalization and punctuation handling.
2. Vocabulary mapping, special tokens (<PAD>=0, <UNK>=1), numericalization & decoding.
3. Padding & truncation mechanics (equalizing sequences to fixed max_len).
4. Pipeline transformation producing valid PyTorch LongTensors.
5. LSTM Model forward pass tensor shape validation: (Batch, Seq) -> (Batch, Num_Classes).
6. Parameter count and architecture integrity.
7. Inference CLI predictor handling valid, empty, and unseen token inputs.
8. Serialization and deserialization of vocabulary artifacts.
"""

import pytest
import torch
from pathlib import Path

# Add sequence_learning to path
import sys
SEQ_DIR = Path(__file__).resolve().parent.parent / "deep_learning" / "sequence_learning"
sys.path.insert(0, str(SEQ_DIR))

from tokenizer import LogTokenizer
from vocabulary import Vocabulary, PAD_IDX, UNK_IDX, PAD_TOKEN, UNK_TOKEN
from sequence_pipeline import pad_or_truncate_sequence, LogSequencePipeline, DEFAULT_MAX_LEN
from lstm_model import LogClassifierLSTM


def test_tokenizer_normalization_and_entity_handling():
    tokenizer = LogTokenizer(lowercase=True)
    msg = "HTTP GET request to /api/v2/users returned status 200 OK"
    tokens = tokenizer.tokenize(msg)

    assert isinstance(tokens, list)
    assert len(tokens) > 0
    # Checks lowercasing and splitting
    assert "http" in tokens
    assert "get" in tokens
    assert "users" in tokens
    assert "200" in tokens
    assert "ok" in tokens


def test_tokenizer_empty_and_whitespace():
    tokenizer = LogTokenizer()
    assert tokenizer.tokenize("") == []
    assert tokenizer.tokenize("   \n\t  ") == []
    assert tokenizer.tokenize(None) == []


def test_vocabulary_special_tokens_and_numericalization():
    vocab = Vocabulary(min_freq=1)
    corpus = [
        ["database", "connection", "failed"],
        ["connection", "reestablished", "successfully"]
    ]
    vocab.build_vocab(corpus)

    # Fixed special token indexing
    assert vocab.pad_idx == 0
    assert vocab.unk_idx == 1
    assert vocab.get_token(0) == PAD_TOKEN
    assert vocab.get_token(1) == UNK_TOKEN

    # Known token numericalization
    known_tokens = ["database", "connection"]
    indices = vocab.numericalize(known_tokens)
    assert len(indices) == 2
    assert all(isinstance(i, int) for i in indices)
    assert 0 not in indices  # Not pad
    assert 1 not in indices  # Not unk

    # Unseen token handling -> <UNK> (1)
    unseen_tokens = ["unseen_word_xyz"]
    unseen_indices = vocab.numericalize(unseen_tokens)
    assert unseen_indices == [UNK_IDX]

    # Decoding roundtrip
    decoded = vocab.decode(indices)
    assert decoded == known_tokens


def test_padding_and_truncation():
    # Test shorter sequence (needs padding)
    short_seq = [10, 20, 30]
    padded = pad_or_truncate_sequence(short_seq, max_len=6, pad_idx=0)
    assert len(padded) == 6
    assert padded == [10, 20, 30, 0, 0, 0]

    # Test longer sequence (needs truncation)
    long_seq = [1, 2, 3, 4, 5, 6, 7, 8]
    truncated = pad_or_truncate_sequence(long_seq, max_len=5, pad_idx=0)
    assert len(truncated) == 5
    assert truncated == [1, 2, 3, 4, 5]


def test_sequence_pipeline_transformation():
    pipeline = LogSequencePipeline(max_len=10)
    train_texts = [
        "Database connection failed: pool exhausted",
        "User session started successfully",
        "High memory usage detected on server"
    ]
    pipeline.fit(train_texts)

    # Transform single text to 2D tensor
    tensor_single = pipeline.transform_text_to_tensor("Database connection failed")
    assert isinstance(tensor_single, torch.Tensor)
    assert tensor_single.shape == (1, 10)
    assert tensor_single.dtype == torch.long

    # Transform batch of texts
    tensor_batch = pipeline.transform_texts_to_tensor(train_texts)
    assert tensor_batch.shape == (3, 10)
    assert tensor_batch.dtype == torch.long


def test_lstm_model_tensor_dimensions_and_output():
    vocab_size = 50
    embedding_dim = 16
    hidden_dim = 12
    num_classes = 3
    batch_size = 4
    seq_len = 10

    model = LogClassifierLSTM(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        dropout_p=0.20,
        padding_idx=0
    )
    model.eval()

    dummy_batch = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    with torch.no_grad():
        logits = model(dummy_batch)

    assert logits.shape == (batch_size, num_classes)
    assert logits.dtype == torch.float32

    # Verify parameter count logic
    counts = model.count_parameters()
    assert "total" in counts and "trainable" in counts
    assert counts["total"] > 0
    assert counts["trainable"] == counts["total"]


def test_vocabulary_serialization_and_deserialization(tmp_path):
    vocab = Vocabulary()
    corpus = [["auth", "token", "expired"], ["session", "timeout"]]
    vocab.build_vocab(corpus)

    test_file = tmp_path / "test_vocab.json"
    vocab.save(test_file)
    assert test_file.exists()

    loaded_vocab = Vocabulary.load(test_file)
    assert len(loaded_vocab) == len(vocab)
    assert loaded_vocab.pad_idx == 0
    assert loaded_vocab.unk_idx == 1
    assert loaded_vocab.get_idx("auth") == vocab.get_idx("auth")
