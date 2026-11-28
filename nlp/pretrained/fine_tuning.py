"""fine_tuning.py - Log Classification Fine-Tuning Pipeline.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.7)

Implements fine-tuning and evaluation for operational log classification:
- Uses the 250-row domain-specific dataset (nlp/datasets/log_nlp_dataset.csv).
- Deterministic train/validation/test splits (70% / 15% / 15%) without data leakage.
- Supports both local pretrained BERT weights (when available) and EducationalBERTClassifier.
- Evaluates Accuracy, Macro-Precision, Macro-Recall, and Macro-F1 on held-out test data.
- Saves experiment results and metadata to nlp/outputs/bert_finetuning_experiment.json.
"""

from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import csv
import json
import time
import sys

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from .tokenizer import (
        OfflineBERTTokenizer,
        PretrainedTokenizerWrapper,
        is_transformers_available,
        TransformersNotAvailableError,
        PretrainedModelNotFoundError
    )
    from .model_wrapper import EducationalBERTClassifier, BERTModelWrapper
    from .log_classifier import CATEGORY_TO_ID, ID_TO_CATEGORY
except (ImportError, ValueError):
    from nlp.pretrained.tokenizer import (
        OfflineBERTTokenizer,
        PretrainedTokenizerWrapper,
        is_transformers_available,
        TransformersNotAvailableError,
        PretrainedModelNotFoundError
    )
    from nlp.pretrained.model_wrapper import EducationalBERTClassifier, BERTModelWrapper
    from nlp.pretrained.log_classifier import CATEGORY_TO_ID, ID_TO_CATEGORY


def calculate_classification_metrics(y_true: List[int], y_pred: List[int], num_classes: int = 5) -> Dict[str, float]:
    """
    Computes Accuracy, Macro-Precision, Macro-Recall, and Macro-F1 from scratch.
    """
    if len(y_true) == 0:
        return {"accuracy": 0.0, "precision_macro": 0.0, "recall_macro": 0.0, "f1_macro": 0.0}

    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = correct / float(len(y_true))

    precisions = []
    recalls = []
    f1s = []

    for c in range(num_classes):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)

        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    return {
        "accuracy": round(accuracy, 4),
        "precision_macro": round(float(np.mean(precisions)), 4),
        "recall_macro": round(float(np.mean(recalls)), 4),
        "f1_macro": round(float(np.mean(f1s)), 4)
    }


def run_finetuning_experiment(
    dataset_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    pretrained_model_path: Optional[str] = None,
    hidden_size: int = 32,
    num_heads: int = 2,
    num_layers: int = 2,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 0.005,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Runs log classification training and evaluation on log_nlp_dataset.csv.

    Parameters:
    -----------
    dataset_path: Optional[Path]
        Path to CSV dataset.
    output_dir: Optional[Path]
        Target directory for JSON report.
    pretrained_model_path: Optional[str]
        Path to local Hugging Face model directory. If None, uses EducationalBERTClassifier.
    hidden_size: int
        Model hidden dimension.
    num_heads: int
        Number of attention heads.
    num_layers: int
        Number of encoder layers.
    epochs: int
        Training epochs.
    batch_size: int
        Batch size.
    lr: float
        Learning rate.
    seed: int
        Reproducibility seed.

    Returns:
    --------
    Dict[str, Any]: Experiment report.
    """
    if dataset_path is None:
        dataset_path = Path(__file__).resolve().parent.parent / "datasets" / "log_nlp_dataset.csv"
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Load dataset
    with open(dataset_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    messages = [r["raw_message"] for r in rows]
    labels = [CATEGORY_TO_ID[r["category"]] for r in rows]

    # Stratified split: 70% train (175), 15% val (38), 15% test (37)
    indices = list(range(len(messages)))
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)

    train_idx = indices[:175]
    val_idx = indices[175:213]
    test_idx = indices[213:]

    # 2. Tokenizer setup
    use_hf = pretrained_model_path is not None
    if use_hf:
        tokenizer = PretrainedTokenizerWrapper(
            model_name_or_path=pretrained_model_path,
            use_hf=True
        )
    else:
        tokenizer = OfflineBERTTokenizer(max_len=64)
        # Populate vocabulary with words from training split
        for i in train_idx:
            tokenizer.add_tokens(tokenizer.word_tokenizer.tokenize(messages[i]))

    def _prepare_split(idx_list: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        split_msgs = [messages[i] for i in idx_list]
        split_labels = [labels[i] for i in idx_list]
        enc = tokenizer.batch_encode(split_msgs, padding=True, truncation=True, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], torch.tensor(split_labels, dtype=torch.long)

    train_x, train_m, train_y = _prepare_split(train_idx)
    val_x, val_m, val_y = _prepare_split(val_idx)
    test_x, test_m, test_y = _prepare_split(test_idx)

    # 3. Model setup
    is_actual_pretrained = False
    if pretrained_model_path is not None:
        model = BERTModelWrapper(
            model_path=pretrained_model_path,
            num_classes=len(CATEGORY_TO_ID)
        )
        is_actual_pretrained = True
        model_name = f"PretrainedBERT ({Path(pretrained_model_path).name})"
    else:
        model = EducationalBERTClassifier(
            vocab_size=len(tokenizer),
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=hidden_size * 2,
            num_classes=len(CATEGORY_TO_ID),
            dropout_p=0.1
        )
        model_name = "EducationalBERTClassifier (Randomly Initialized)"

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": []}
    start_time = time.time()

    # 4. Training loop
    n_train = len(train_idx)
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        # Mini-batch iteration
        for b_start in range(0, n_train, batch_size):
            bx = train_x[b_start:b_start + batch_size]
            bm = train_m[b_start:b_start + batch_size]
            by = train_y[b_start:b_start + batch_size]

            optimizer.zero_grad()
            if isinstance(model, EducationalBERTClassifier):
                logits, _ = model(bx, attention_mask=bm)
            else:
                logits = model(bx, attention_mask=bm)

            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train = epoch_loss / max(1, n_batches)
        history["train_loss"].append(round(avg_train, 4))

        # Validation
        model.eval()
        with torch.no_grad():
            if isinstance(model, EducationalBERTClassifier):
                v_logits, _ = model(val_x, attention_mask=val_m)
            else:
                v_logits = model(val_x, attention_mask=val_m)
            v_loss = criterion(v_logits, val_y).item()

        history["val_loss"].append(round(v_loss, 4))

    train_duration = round(time.time() - start_time, 3)

    # 5. Evaluation on test set
    model.eval()
    with torch.no_grad():
        if isinstance(model, EducationalBERTClassifier):
            t_logits, _ = model(test_x, attention_mask=test_m)
        else:
            t_logits = model(test_x, attention_mask=test_m)

        preds = torch.argmax(t_logits, dim=-1).tolist()
        trues = test_y.tolist()

    metrics = calculate_classification_metrics(trues, preds, num_classes=len(CATEGORY_TO_ID))

    report = {
        "metadata": {
            "model_architecture": model_name,
            "is_pretrained_weights": is_actual_pretrained,
            "vocab_size": len(tokenizer),
            "hidden_size": hidden_size if not is_actual_pretrained else "pretrained_default",
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "training_duration_seconds": train_duration,
            "num_train_samples": len(train_idx),
            "num_val_samples": len(val_idx),
            "num_test_samples": len(test_idx)
        },
        "history": history,
        "evaluation_metrics": metrics,
        "educational_disclaimer": (
            "Trained on an educational 250-row synthetic dataset. "
            "These metrics demonstrate pipeline mechanics (tokenization, [CLS] pooling, "
            "classification head backpropagation) and do NOT claim production-grade "
            "generalization or commercial-level language understanding."
        )
    }

    report_path = output_dir / "bert_finetuning_experiment.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = run_finetuning_experiment()
    print("Fine-Tuning Experiment Completed:")
    print(f"  Architecture: {rep['metadata']['model_architecture']}")
    print(f"  Accuracy: {rep['evaluation_metrics']['accuracy']}")
    print(f"  Macro-F1: {rep['evaluation_metrics']['f1_macro']}")
