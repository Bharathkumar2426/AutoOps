"""compare_recurrent_models.py - Controlled 3-Way Comparative Benchmark (RNN vs LSTM vs GRU).

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.4)

Conducts a controlled, fair experimental benchmark comparing Vanilla RNN, LSTM, and GRU
on the 250-row synthetic log dataset (nlp/datasets/log_nlp_dataset.csv).

Experimental Controls:
1. Identical 70/15/15 train/val/test splits across all three models.
2. Identical preprocessing, tokenization, and vocabulary.
3. Identical embedding dimension (32), hidden dimension (32), learning rate, and batch size.
4. Tracks parameter counts, training loss per epoch, validation loss per epoch,
   gradient norm observations, and test metrics (Accuracy, Precision, Recall, Macro-F1).
5. Saves benchmark results to nlp/outputs/recurrent_comparison.json.

Educational Framing:
The results reflect performance on a small synthetic dataset of 250 samples.
They illustrate algorithmic trade-offs (e.g. parameter efficiency and gradient flow),
not evidence of production superiority.
"""

from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional
import csv
import json
import time
import random
import sys

# Ensure repository root is in sys.path for standalone script execution
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from nlp.preprocessing.log_preprocessor import LogPreprocessor
from nlp.tokenization.vocabulary import Vocabulary
from nlp.tokenization.padding import pad_batch
from nlp.sequence_models.sequence_classifier import RecurrentLogClassifier, count_parameters


CATEGORY_MAP = {
    "Database": 0,
    "Network": 1,
    "Security": 2,
    "Resource": 3,
    "Application": 4
}


def load_and_split_dataset(
    dataset_path: Path,
    seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Loads log_nlp_dataset.csv and performs stratified 70/15/15 split.
    """
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    # Stratify by category
    by_category: Dict[str, List[Dict[str, Any]]] = {}
    for row in reader:
        cat = row["category"]
        by_category.setdefault(cat, []).append(row)

    rng = random.Random(seed)
    train_set: List[Dict[str, Any]] = []
    val_set: List[Dict[str, Any]] = []
    test_set: List[Dict[str, Any]] = []

    for cat, items in by_category.items():
        shuffled = list(items)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)

        train_set.extend(shuffled[:n_train])
        val_set.extend(shuffled[n_train:n_train + n_val])
        test_set.extend(shuffled[n_train + n_val:])

    # Final shuffle per split
    rng.shuffle(train_set)
    rng.shuffle(val_set)
    rng.shuffle(test_set)

    return train_set, val_set, test_set


def build_batches(
    samples: List[Dict[str, Any]],
    preprocessor: LogPreprocessor,
    vocab: Vocabulary,
    batch_size: int = 16
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Preprocesses, tokenizes, and batches dataset samples into PyTorch tensors.
    """
    batches = []
    for i in range(0, len(samples), batch_size):
        chunk = samples[i:i + batch_size]
        raw_msgs = [s["raw_message"] for s in chunk]
        labels = [CATEGORY_MAP[s["category"]] for s in chunk]

        # Preprocess & tokenize
        processed = preprocessor.preprocess_batch(raw_msgs)
        token_id_seqs = [vocab.encode(p.tokens) for p in processed]

        # Guard against zero-length tokenization by using fallback UNK
        guarded_seqs = [seq if len(seq) > 0 else [Vocabulary.UNK_IDX] for seq in token_id_seqs]

        # Pad batch
        padded_batch = pad_batch(guarded_seqs, pad_idx=Vocabulary.PAD_IDX, padding_side="post")
        input_ids = torch.tensor(padded_batch.padded_tokens, dtype=torch.long)
        lengths = torch.tensor(padded_batch.lengths, dtype=torch.long)
        targets = torch.tensor(labels, dtype=torch.long)

        batches.append((input_ids, lengths, targets))
    return batches


def calculate_metrics(y_true: List[int], y_pred: List[int], num_classes: int = 5) -> Dict[str, float]:
    """Computes multiclass Accuracy, Macro-Precision, Macro-Recall, and Macro-F1."""
    total = len(y_true)
    if total == 0:
        return {"accuracy": 0.0, "macro_precision": 0.0, "macro_recall": 0.0, "macro_f1": 0.0}

    accuracy = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / float(total)

    precisions = []
    recalls = []
    f1s = []

    for c in range(num_classes):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)

        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    return {
        "accuracy": round(float(accuracy), 4),
        "macro_precision": round(float(np.mean(precisions)), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4)
    }


def train_and_eval_model(
    cell_type: str,
    train_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    val_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    test_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    vocab_size: int,
    embedding_dim: int = 32,
    hidden_dim: int = 32,
    num_classes: int = 5,
    epochs: int = 5,
    lr: float = 0.01,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Trains a single recurrent architecture and evaluates test performance.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = RecurrentLogClassifier(
        cell_type=cell_type,
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        num_layers=1,
        dropout_p=0.1,
        padding_idx=Vocabulary.PAD_IDX
    )

    param_count = count_parameters(model)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {
        "cell_type": cell_type,
        "parameter_count": param_count,
        "train_loss_per_epoch": [],
        "val_loss_per_epoch": [],
        "grad_norms_per_epoch": [],
        "training_time_seconds": 0.0
    }

    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        epoch_losses = []
        epoch_grad_norms = []

        for input_ids, lengths, targets in train_batches:
            optimizer.zero_grad()
            logits = model(input_ids, lengths)
            loss = criterion(logits, targets)
            loss.backward()

            # Measure gradient norm across all model parameters
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.detach().data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
            epoch_grad_norms.append(total_norm)

            # Gradient clipping for numerical stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_losses.append(loss.item())

        # Validation phase
        model.eval()
        val_losses = []
        with torch.no_grad():
            for input_ids, lengths, targets in val_batches:
                logits = model(input_ids, lengths)
                loss = criterion(logits, targets)
                val_losses.append(loss.item())

        mean_train_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        mean_val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        mean_grad_norm = float(np.mean(epoch_grad_norms)) if epoch_grad_norms else 0.0

        history["train_loss_per_epoch"].append(round(mean_train_loss, 4))
        history["val_loss_per_epoch"].append(round(mean_val_loss, 4))
        history["grad_norms_per_epoch"].append(round(mean_grad_norm, 4))

    history["training_time_seconds"] = round(time.time() - start_time, 4)

    # Final test set evaluation
    model.eval()
    test_true: List[int] = []
    test_preds: List[int] = []

    with torch.no_grad():
        for input_ids, lengths, targets in test_batches:
            logits = model(input_ids, lengths)
            preds = torch.argmax(logits, dim=1).tolist()
            test_preds.extend(preds)
            test_true.extend(targets.tolist())

    metrics = calculate_metrics(test_true, test_preds, num_classes=num_classes)
    history["test_metrics"] = metrics

    return history


def run_recurrent_benchmark(
    dataset_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    epochs: int = 5,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Runs the 3-way benchmark comparing RNN, LSTM, and GRU and saves results to JSON.
    """
    if dataset_path is None:
        dataset_path = Path(__file__).resolve().parent.parent / "datasets" / "log_nlp_dataset.csv"
    if output_path is None:
        output_path = Path(__file__).resolve().parent.parent / "outputs" / "recurrent_comparison.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset
    train_samples, val_samples, test_samples = load_and_split_dataset(dataset_path, seed=seed)

    # 2. Fit vocabulary on training split only (zero leakage)
    preprocessor = LogPreprocessor(mask_entities=True, remove_stop_words=True)
    train_processed = preprocessor.preprocess_batch([s["raw_message"] for s in train_samples])

    vocab = Vocabulary(min_freq=1)
    vocab.build_vocab([p.tokens for p in train_processed])
    vocab_size = len(vocab)

    # 3. Build batches
    train_batches = build_batches(train_samples, preprocessor, vocab, batch_size=16)
    val_batches = build_batches(val_samples, preprocessor, vocab, batch_size=16)
    test_batches = build_batches(test_samples, preprocessor, vocab, batch_size=16)

    # 4. Train and benchmark each architecture
    architectures = ["rnn", "lstm", "gru"]
    results = {}

    for arch in architectures:
        model_stats = train_and_eval_model(
            cell_type=arch,
            train_batches=train_batches,
            val_batches=val_batches,
            test_batches=test_batches,
            vocab_size=vocab_size,
            embedding_dim=32,
            hidden_dim=32,
            num_classes=5,
            epochs=epochs,
            lr=0.01,
            seed=seed
        )
        results[arch] = model_stats

    summary = {
        "metadata": {
            "dataset": str(dataset_path.name),
            "total_samples": len(train_samples) + len(val_samples) + len(test_samples),
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "test_samples": len(test_samples),
            "vocab_size": vocab_size,
            "embedding_dim": 32,
            "hidden_dim": 32,
            "epochs": epochs,
            "random_seed": seed,
            "educational_notice": (
                "Benchmark performed on a 250-sample synthetic dataset. Results illustrate architectural "
                "trade-offs and gradient stability, not evidence of production generalization."
            )
        },
        "models": results
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    benchmark_report = run_recurrent_benchmark()
    print("Recurrent Benchmark Finished Successfully:")
    for arch, data in benchmark_report["models"].items():
        print(f"  [{arch.upper()}] Params: {data['parameter_count']} | Test Acc: {data['test_metrics']['accuracy']} | Test F1: {data['test_metrics']['macro_f1']} | Time: {data['training_time_seconds']}s")
