"""anomaly_pipeline.py - Deterministic Text Projection & Leak-Free Partitioning.

AutoOps AI – Phase 4.6: Anomaly Detection Using Autoencoders

Text Representation Strategy:
Instead of sparse TF-IDF (which drops words and collapses to zero vectors) or random unconstrained
embeddings with arbitrary -1.0 assignments, this pipeline uses:
1. Tokenization via our existing deterministic LogTokenizer.
2. Term-frequency vectorization over the vocabulary.
3. Deterministic Random Projection (Johnson-Lindenstrauss projection) into continuous R^32.
   - Fixed Gaussian projection matrix R in R^(V x 32) generated with fixed seed=42.
   - Smoothly projects token frequencies into a continuous 32-dimensional subspace.
   - Normalized by L2 norm to ensure geometric scale consistency.

Dataset Partitioning:
- Normal Telemetry ('INFO' - 13 samples):
  -> 9 Train (Autoencoder fits strictly on these normal vectors)
  -> 2 Validation (Out-of-sample threshold check)
  -> 2 Test (Quarantined for final evaluation)
- Anomalous Telemetry ('WARNING' & 'ERROR' - 26 samples):
  -> 2 Validation (1 WARNING, 1 ERROR for threshold validation check)
  -> 24 Test (Quarantined for final evaluation)
"""

from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
import json
import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split, KFold

import sys
SEQ_DIR = Path(__file__).resolve().parent.parent / "sequence_learning"
sys.path.insert(0, str(SEQ_DIR))
from tokenizer import LogTokenizer
from vocabulary import Vocabulary, PAD_IDX, UNK_IDX

DATASET_PATH = Path("ml/log_dataset.csv")
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = OUTPUTS_DIR / "embedding_config.json"

PROJECTION_DIM = 32


class DeterministicProjector:
    """
    Projects raw log text into a continuous 32-dimensional feature space using
    tokenization and deterministic linear random projection (Johnson-Lindenstrauss).
    """
    def __init__(self, vocab: Vocabulary, projection_dim: int = PROJECTION_DIM, seed: int = 42):
        self.vocab = vocab
        self.projection_dim = projection_dim
        self.tokenizer = LogTokenizer()
        self.vocab_size = len(vocab)

        # Deterministic projection matrix R ~ N(0, 1 / projection_dim)
        rng = np.random.RandomState(seed)
        self.projection_matrix = rng.randn(self.vocab_size, projection_dim).astype(np.float32) / np.sqrt(projection_dim)

    def transform_text_to_tensor(self, text: str) -> torch.FloatTensor:
        """Converts a single log message string into a continuous 1x32 FloatTensor."""
        if not text or not isinstance(text, str) or not text.strip():
            return torch.zeros((1, self.projection_dim), dtype=torch.float32)

        tokens = self.tokenizer.tokenize(text.strip())
        if not tokens:
            return torch.zeros((1, self.projection_dim), dtype=torch.float32)

        # Build term frequency vector over vocabulary
        tf_vec = np.zeros(self.vocab_size, dtype=np.float32)
        for t in tokens:
            idx = self.vocab.get_idx(t)
            tf_vec[idx] += 1.0

        # Normalize TF
        total_tokens = len(tokens)
        if total_tokens > 0:
            tf_vec /= total_tokens

        # Project into 32 dimensions: x = tf @ R
        projected = np.dot(tf_vec, self.projection_matrix)  # shape: (projection_dim,)

        # L2-normalize
        norm = np.linalg.norm(projected)
        if norm > 1e-6:
            projected = projected / norm
        else:
            projected = np.zeros(self.projection_dim, dtype=np.float32)

        return torch.tensor(projected, dtype=torch.float32).unsqueeze(0)

    def transform_texts_to_tensor(self, texts: List[str]) -> torch.FloatTensor:
        """Converts a list of log message strings into an Nx32 FloatTensor."""
        tensors = [self.transform_text_to_tensor(t) for t in texts]
        return torch.cat(tensors, dim=0)


def prepare_anomaly_datasets(
    batch_size: int = 4,
    random_state: int = 42
) -> Tuple[DeterministicProjector, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Partitions the authentic 39-sample dataset and generates continuous projection DataLoaders.
    """
    vocab_file = SEQ_DIR / "outputs" / "log_vocab.json"
    if vocab_file.exists():
        vocab = Vocabulary.load(vocab_file)
    else:
        vocab = Vocabulary()
        df_temp = pd.read_csv(DATASET_PATH)
        tokenizer = LogTokenizer()
        corpus = [tokenizer.tokenize(m) for m in df_temp[df_temp["label"] == "INFO"]["message"]]
        vocab.build_vocab(corpus)

    projector = DeterministicProjector(vocab=vocab, projection_dim=PROJECTION_DIM, seed=random_state)

    df = pd.read_csv(DATASET_PATH)
    normal_df = df[df["label"] == "INFO"].reset_index(drop=True)
    anomalous_df = df[df["label"].isin(["WARNING", "ERROR"])].reset_index(drop=True)

    # 1. Normal Partitioning (13 samples -> 9 train, 2 val, 2 test)
    norm_dev_df, norm_test_df = train_test_split(
        normal_df, test_size=2, random_state=random_state
    )
    norm_train_df, norm_val_df = train_test_split(
        norm_dev_df, test_size=2, random_state=random_state
    )

    # 2. Anomalous Partitioning (26 samples -> 2 val, 24 test)
    anom_test_df, anom_val_df = train_test_split(
        anomalous_df, test_size=2, random_state=random_state, stratify=anomalous_df["label"]
    )

    # 3. Transform sets to continuous tensors (Shape: N, 32)
    X_norm_train = projector.transform_texts_to_tensor(norm_train_df["message"].tolist())
    X_norm_val = projector.transform_texts_to_tensor(norm_val_df["message"].tolist())
    X_norm_test = projector.transform_texts_to_tensor(norm_test_df["message"].tolist())

    X_anom_val = projector.transform_texts_to_tensor(anom_val_df["message"].tolist())
    X_anom_test = projector.transform_texts_to_tensor(anom_test_df["message"].tolist())

    # 4. DataLoaders for unsupervised reconstruction (X, X) with deterministic generator
    train_dataset = TensorDataset(X_norm_train, X_norm_train)
    val_dataset = TensorDataset(X_norm_val, X_norm_val)

    gen = torch.Generator().manual_seed(random_state)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    eval_data = {
        "norm_train_messages": norm_train_df["message"].tolist(),
        "norm_train_tensor": X_norm_train,
        "norm_val_messages": norm_val_df["message"].tolist(),
        "norm_val_tensor": X_norm_val,
        "norm_test_messages": norm_test_df["message"].tolist(),
        "norm_test_tensor": X_norm_test,
        "anom_val_messages": anom_val_df["message"].tolist(),
        "anom_val_labels": anom_val_df["label"].tolist(),
        "anom_val_tensor": X_anom_val,
        "anom_test_messages": anom_test_df["message"].tolist(),
        "anom_test_labels": anom_test_df["label"].tolist(),
        "anom_test_tensor": X_anom_test,
        "projection_dim": PROJECTION_DIM,
        "embedding_dim": PROJECTION_DIM
    }

    # Save projector config
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "projection_dim": PROJECTION_DIM,
            "vocab_size": len(vocab),
            "representation": "deterministic_random_projection"
        }, f, indent=2)

    return projector, train_loader, val_loader, eval_data


# Aliases for backward compatibility
DenseLogEmbedder = DeterministicProjector
prepare_dense_anomaly_datasets = prepare_anomaly_datasets


if __name__ == "__main__":
    print("=" * 75)
    print("AUTOOPS AI – DETERMINISTIC PROJECTION PIPELINE VERIFICATION")
    print("=" * 75)

    projector, train_loader, val_loader, eval_data = prepare_anomaly_datasets()

    print(f"\n1. Normal Training Logs   : {len(train_loader.dataset)} samples")
    print(f"2. Normal Validation Logs : {len(eval_data['norm_val_messages'])} samples")
    print(f"3. Normal Test Logs       : {len(eval_data['norm_test_messages'])} samples (Quarantined)")
    print(f"4. Anomalous Test Logs    : {len(eval_data['anom_test_messages'])} samples (Quarantined)")
    print(f"5. Projection Dimension   : {eval_data['projection_dim']} continuous features")
    print(f"6. Train Tensor Shape     : {train_loader.dataset.tensors[0].shape}")

    sample_normal = projector.transform_text_to_tensor("AutoOps service initialized. Version: 1.0.0")
    sample_anomaly = projector.transform_text_to_tensor("Database connection failed: connection pool exhausted")
    sample_empty = projector.transform_text_to_tensor("")

    print(f"\nVector Checks:")
    print(f"  • Normal Log Vector Norm  : {torch.norm(sample_normal).item():.4f}")
    print(f"  • Anomaly Log Vector Norm : {torch.norm(sample_anomaly).item():.4f}")
    print(f"  • Empty Message Norm      : {torch.norm(sample_empty).item():.4f}")

    print("\n" + "=" * 75)
    print("PROJECTION PIPELINE VERIFIED.")
    print("=" * 75)
