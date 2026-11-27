"""sequence_pipeline.py - Sequence Transformation, Padding, and PyTorch DataLoaders.

AutoOps AI – Sequence Learning Fundamentals

This module handles:
1. Padding and truncating token sequences to a fixed sequence length (max_len).
2. Converting token sequences into 2D dense PyTorch LongTensors (Batch_Size, Max_Length).
3. Implementing custom PyTorch Dataset (LogSequenceDataset).
4. Partitioning the authentic 39-sample log dataset into leak-free splits:
   - 25 Training samples (vocabulary fitted strictly on this split).
   - 6 Validation samples (isolated for early stopping).
   - 8 Held-out test samples (quarantined for final evaluation).
5. Wrapping into PyTorch DataLoaders for sequence models (RNN, LSTM).
"""

from pathlib import Path
from typing import List, Tuple, Dict, Optional
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from tokenizer import LogTokenizer
from vocabulary import Vocabulary, PAD_IDX, UNK_IDX

DATASET_PATH = Path("ml/log_dataset.csv")
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
VOCAB_PATH = OUTPUTS_DIR / "log_vocab.json"

DEFAULT_MAX_LEN = 12
CLASS_TO_IDX = {"INFO": 0, "WARNING": 1, "ERROR": 2}
IDX_TO_CLASS = {0: "INFO", 1: "WARNING", 2: "ERROR"}


def pad_or_truncate_sequence(
    indices: List[int],
    max_len: int = DEFAULT_MAX_LEN,
    pad_idx: int = PAD_IDX,
    post_padding: bool = True
) -> List[int]:
    """
    Equalizes an integer sequence to max_len by truncating or padding.
    
    Args:
        indices: List of integer token IDs.
        max_len: Fixed target sequence length.
        pad_idx: Padding integer token index (default: 0).
        post_padding: If True, pads at the end; if False, pads at the beginning.
        
    Returns:
        Fixed-length list of length max_len.
    """
    if len(indices) > max_len:
        # Truncate to max_len
        return indices[:max_len]
    else:
        # Pad up to max_len
        pad_count = max_len - len(indices)
        if post_padding:
            return indices + [pad_idx] * pad_count
        else:
            return [pad_idx] * pad_count + indices


class LogSequenceDataset(Dataset):
    """
    PyTorch Dataset yielding (sequence_tensor, label_tensor).
    sequence_tensor: torch.LongTensor of shape (max_len,)
    label_tensor   : torch.LongTensor scalar ()
    """
    def __init__(self, sequences: torch.LongTensor, labels: torch.LongTensor):
        self.sequences = sequences
        self.labels = labels

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.LongTensor, torch.LongTensor]:
        return self.sequences[idx], self.labels[idx]


class LogSequencePipeline:
    """
    End-to-end sequence transformer encapsulating Tokenizer, Vocabulary, and Padding.
    """
    def __init__(self, max_len: int = DEFAULT_MAX_LEN, tokenizer: Optional[LogTokenizer] = None):
        self.max_len = max_len
        self.tokenizer = tokenizer or LogTokenizer()
        self.vocab = Vocabulary()
        self.class_to_idx = CLASS_TO_IDX
        self.idx_to_class = IDX_TO_CLASS
        self.is_fitted = False

    def fit(self, texts: List[str]):
        """Fits vocabulary strictly on provided training texts."""
        tokenized_corpus = [self.tokenizer.tokenize(t) for t in texts]
        self.vocab.build_vocab(tokenized_corpus)
        self.is_fitted = True
        return self

    def transform_text_to_tensor(self, text: str) -> torch.LongTensor:
        """Transforms a single raw log text into a 2D LongTensor of shape (1, max_len)."""
        if not self.is_fitted:
            raise RuntimeError("Pipeline has not been fitted! Call fit() first.")
        tokens = self.tokenizer.tokenize(text)
        indices = self.vocab.numericalize(tokens)
        padded = pad_or_truncate_sequence(indices, max_len=self.max_len, pad_idx=self.vocab.pad_idx)
        return torch.tensor([padded], dtype=torch.long)

    def transform_texts_to_tensor(self, texts: List[str]) -> torch.LongTensor:
        """Transforms a list of texts into a 2D LongTensor of shape (N, max_len)."""
        if not self.is_fitted:
            raise RuntimeError("Pipeline has not been fitted! Call fit() first.")
        batch_indices = []
        for text in texts:
            tokens = self.tokenizer.tokenize(text)
            indices = self.vocab.numericalize(tokens)
            padded = pad_or_truncate_sequence(indices, max_len=self.max_len, pad_idx=self.vocab.pad_idx)
            batch_indices.append(padded)
        return torch.tensor(batch_indices, dtype=torch.long)

    def transform_labels_to_tensor(self, labels: List[str]) -> torch.LongTensor:
        """Maps string labels ['INFO', 'WARNING', 'ERROR'] to 1D LongTensor."""
        indices = [self.class_to_idx[l.strip().upper()] for l in labels]
        return torch.tensor(indices, dtype=torch.long)

    def save(self, filepath: Path):
        """Saves vocabulary artifact to JSON."""
        self.vocab.save(filepath)

    def load(self, filepath: Path):
        """Loads vocabulary artifact from JSON."""
        self.vocab = Vocabulary.load(filepath)
        self.is_fitted = True
        return self


def prepare_log_sequences(
    batch_size: int = 8,
    max_len: int = DEFAULT_MAX_LEN,
    random_state: int = 42
):
    """
    Prepares leak-free sequence datasets and PyTorch DataLoaders.
    
    Split structure:
    - 39 authentic log records.
    - 8 Held-out test logs (quarantined, 20% stratified).
    - 31 Development logs (80% stratified):
      -> 25 Training logs (~80% of dev, vocabulary fitted strictly here).
      -> 6 Validation logs (~20% of dev, isolated for early stopping).
    """
    df = pd.read_csv(DATASET_PATH)
    X = df["message"]
    y = df["label"]

    # 1. Stratified 80/20 train/test split (Identical held-out test set to Phase 3 & 4.4)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    # 2. Stratified train/val split from development set ONLY (zero test leakage)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=6, random_state=random_state, stratify=y_dev
    )

    # 3. Fit pipeline vocabulary strictly on X_train
    pipeline = LogSequencePipeline(max_len=max_len)
    pipeline.fit(X_train.tolist())

    # 4. Transform all sets to sequence LongTensors
    X_train_tensor = pipeline.transform_texts_to_tensor(X_train.tolist())
    y_train_tensor = pipeline.transform_labels_to_tensor(y_train.tolist())

    X_val_tensor = pipeline.transform_texts_to_tensor(X_val.tolist())
    y_val_tensor = pipeline.transform_labels_to_tensor(y_val.tolist())

    X_test_tensor = pipeline.transform_texts_to_tensor(X_test.tolist())
    y_test_tensor = pipeline.transform_labels_to_tensor(y_test.tolist())

    # 5. Create PyTorch Datasets & DataLoaders
    train_dataset = LogSequenceDataset(X_train_tensor, y_train_tensor)
    val_dataset = LogSequenceDataset(X_val_tensor, y_val_tensor)
    test_dataset = LogSequenceDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    test_tuple = (X_test, y_test, X_test_tensor, y_test_tensor)
    train_tuple = (X_train, y_train, X_train_tensor, y_train_tensor)
    val_tuple = (X_val, y_val, X_val_tensor, y_val_tensor)

    return pipeline, train_loader, val_loader, test_loader, test_tuple, train_tuple, val_tuple


if __name__ == "__main__":
    print("=" * 75)
    print("AUTOOPS AI – SEQUENCE DATA PIPELINE VERIFICATION")
    print("=" * 75)

    pipeline, train_loader, val_loader, test_loader, (raw_test_x, _, _, _), (raw_tr_x, _, _, _), _ = prepare_log_sequences()

    # Save vocabulary artifact
    pipeline.save(VOCAB_PATH)

    print(f"\n1. Vocabulary size (fitted strictly on {len(raw_tr_x)} training logs): {len(pipeline.vocab)} tokens")
    print(f"2. Max Sequence Length (Uniform T): {pipeline.max_len} tokens")
    print(f"3. Training Tensor shape   : {train_loader.dataset.sequences.shape} (dtype: {train_loader.dataset.sequences.dtype})")
    print(f"4. Validation Tensor shape : {val_loader.dataset.sequences.shape}")
    print(f"5. Test Tensor shape       : {test_loader.dataset.sequences.shape}")
    print(f"6. Saved Vocabulary artifact to: {VOCAB_PATH} ({VOCAB_PATH.stat().st_size} bytes)")

    # Sample batch inspection
    print("\n--- SAMPLE BATCH INSPECTION (BATCH SIZE = 4) ---")
    demo_loader = DataLoader(train_loader.dataset, batch_size=4, shuffle=False)
    batch_x, batch_y = next(iter(demo_loader))
    print(f"Batch Sequences Tensor:\n{batch_x}")
    print(f"\nBatch Labels Tensor   :\n{batch_y}")

    print("\n" + "=" * 75)
    print("SEQUENCE PIPELINE MODULE COMPLETE: Verification successful.")
    print("=" * 75)
