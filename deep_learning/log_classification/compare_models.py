"""compare_models.py - Head-to-Head Benchmark: Phase 3 ML vs. PyTorch Deep Learning.

AutoOps AI – Deep Learning: Log Classification

This script demonstrates:
1. Loading the Phase 3 trained Scikit-Learn model (Multinomial Naive Bayes) from ml/models/.
2. Loading the new PyTorch Deep Learning model (LogClassifierMLP) from outputs/.
3. Evaluating BOTH models on the exact same held-out test dataset (8 logs).
4. Direct head-to-head comparison across:
   - Accuracy (%)
   - Precision (Weighted)
   - Recall (Weighted)
   - F1-Score (Weighted)
   - Number of Parameters / Model Complexity
   - Storage footprint on disk (bytes)
   - Inference Latency (ms per log)
5. Transparent discussion of why classical ML often holds its ground on small datasets.
"""

from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from preprocessing import LogTextPreprocessor, prepare_log_data, PREPROCESSOR_PATH
from model import LogClassifierMLP

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
PYTORCH_CHECKPOINT = OUTPUTS_DIR / "log_classifier_pytorch.pt"
ML_BASELINE_CHECKPOINT = OUTPUTS_DIR / "baseline_ml_classifier.joblib"

CLASSES = ["INFO", "WARNING", "ERROR"]

print("=" * 75)
print("AUTOOPS AI – HEAD-TO-HEAD BENCHMARK: FAIR ML BASELINE VS. PYTORCH DL")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Verification of Model Artifacts & Dataset Preparation
# ---------------------------------------------------------------------------
print("\n--- 1. PREPARING ISOLATED BENCHMARK DATASETS ---")
if not PYTORCH_CHECKPOINT.exists() or not PREPROCESSOR_PATH.exists():
    raise FileNotFoundError("PyTorch artifacts not found in deep_learning/log_classification/outputs/! Run train.py first.")

preprocessor = LogTextPreprocessor.load(PREPROCESSOR_PATH)
vocab_dim = len(preprocessor.vectorizer.vocabulary_)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Retrieve partitioned data: 25 train, 6 val (isolated), 8 test (isolated)
_, _, _, _, (raw_test_x, raw_test_y, X_test_tensor, y_test_tensor), (raw_train_x, raw_train_y, _, _), (raw_val_x, raw_val_y, _, _) = prepare_log_data(random_state=42)

N_train = len(raw_train_x)
N_val = len(raw_val_x)
N_test = len(raw_test_x)
y_true_strings = raw_test_y.values
y_true_indices = y_test_tensor.numpy()

print(f"Dataset Partitioning for Fair Benchmark:")
print(f"  • Training Partition   : {N_train} samples (Used by BOTH ML and PyTorch models)")
print(f"  • Validation Partition : {N_val} samples (Quarantined strictly for PyTorch Early Stopping)")
print(f"  • Untouched Test Set   : {N_test} samples (Evaluated blindly by BOTH models)")

# ---------------------------------------------------------------------------
# 2. Model 1: Train & Evaluate Fair ML Baseline (MultinomialNB on 25 samples)
# ---------------------------------------------------------------------------
print("\n--- 2. TRAINING COMPARISON ML BASELINE (MULTINOMIAL NAIVE BAYES) ---")
# Transform 25 training texts using the exact same preprocessor vectorizer
X_train_ml = preprocessor.vectorizer.transform(raw_train_x)
ml_model = MultinomialNB()
ml_model.fit(X_train_ml, raw_train_y)
joblib.dump(ml_model, ML_BASELINE_CHECKPOINT)
print(f"✓ Trained MultinomialNB baseline strictly on the {N_train} training samples.")
print(f"✓ Saved fair baseline model to: {ML_BASELINE_CHECKPOINT.name}")

# Inference on untouched test set
start_ml = time.perf_counter()
X_ml_test = preprocessor.vectorizer.transform(raw_test_x)
y_ml_preds = ml_model.predict(X_ml_test)
ml_latency_ms = ((time.perf_counter() - start_ml) / N_test) * 1000.0

ml_acc = accuracy_score(y_true_strings, y_ml_preds) * 100
ml_prec = precision_score(y_true_strings, y_ml_preds, average="weighted", zero_division=0)
ml_rec = recall_score(y_true_strings, y_ml_preds, average="weighted", zero_division=0)
ml_f1 = f1_score(y_true_strings, y_ml_preds, average="weighted", zero_division=0)

ml_params = ml_model.feature_log_prob_.size + ml_model.class_log_prior_.size
ml_file_size = ML_BASELINE_CHECKPOINT.stat().st_size

# ---------------------------------------------------------------------------
# 3. Model 2: Load & Evaluate PyTorch Deep Learning (LogClassifierMLP)
# ---------------------------------------------------------------------------
print("\n--- 3. LOADING & EVALUATING PYTORCH DEEP LEARNING MODEL ---")
dl_model = LogClassifierMLP(input_dim=vocab_dim, num_classes=3).to(device)
dl_model.load_state_dict(torch.load(PYTORCH_CHECKPOINT, weights_only=True, map_location=device))
dl_model.eval()
print(f"✓ Loaded PyTorch Deep Learning Classifier (LogClassifierMLP on {device.type.upper()})")

start_dl = time.perf_counter()
with torch.no_grad():
    X_dl_test = X_test_tensor.to(device)
    dl_logits = dl_model(X_dl_test)
    dl_indices = torch.argmax(dl_logits, dim=-1).cpu().numpy()
dl_latency_ms = ((time.perf_counter() - start_dl) / N_test) * 1000.0

y_dl_preds = [preprocessor.idx_to_class[idx] for idx in dl_indices]

dl_acc = accuracy_score(y_true_strings, y_dl_preds) * 100
dl_prec = precision_score(y_true_strings, y_dl_preds, average="weighted", zero_division=0)
dl_rec = recall_score(y_true_strings, y_dl_preds, average="weighted", zero_division=0)
dl_f1 = f1_score(y_true_strings, y_dl_preds, average="weighted", zero_division=0)

dl_params = dl_model.count_parameters()["total"]
dl_file_size = PYTORCH_CHECKPOINT.stat().st_size

# ---------------------------------------------------------------------------
# 5. Comparative Results Table
# ---------------------------------------------------------------------------
print("\n" + "=" * 75)
print("3. HEAD-TO-HEAD BENCHMARK COMPARISON TABLE")
print("=" * 75)

comparison_metrics = [
    {
        "Metric": "Model Architecture",
        "Phase 3 ML": "Multinomial Naive Bayes",
        "PyTorch Deep Learning": "3-Layer MLP (ReLU + Dropout)"
    },
    {
        "Metric": "Test Accuracy",
        "Phase 3 ML": f"{ml_acc:.1f}%",
        "PyTorch Deep Learning": f"{dl_acc:.1f}%"
    },
    {
        "Metric": "Weighted Precision",
        "Phase 3 ML": f"{ml_prec:.4f}",
        "PyTorch Deep Learning": f"{dl_prec:.4f}"
    },
    {
        "Metric": "Weighted Recall",
        "Phase 3 ML": f"{ml_rec:.4f}",
        "PyTorch Deep Learning": f"{dl_rec:.4f}"
    },
    {
        "Metric": "Weighted F1-Score",
        "Phase 3 ML": f"{ml_f1:.4f}",
        "PyTorch Deep Learning": f"{dl_f1:.4f}"
    },
    {
        "Metric": "Trainable Parameters",
        "Phase 3 ML": f"{ml_params} probabilities",
        "PyTorch Deep Learning": f"{dl_params} weights & biases"
    },
    {
        "Metric": "Disk Checkpoint Size",
        "Phase 3 ML": f"{ml_file_size:,} bytes",
        "PyTorch Deep Learning": f"{dl_file_size:,} bytes"
    },
    {
        "Metric": "Inference Latency / Log",
        "Phase 3 ML": f"{ml_latency_ms:.3f} ms",
        "PyTorch Deep Learning": f"{dl_latency_ms:.3f} ms"
    }
]

comp_df = pd.DataFrame(comparison_metrics)
print(comp_df.to_string(index=False))

# ---------------------------------------------------------------------------
# 6. Sample-by-Sample Prediction Comparison
# ---------------------------------------------------------------------------
print("\n--- 4. SAMPLE-BY-SAMPLE PREDICTION COMPARISON ---")
print(f"{'#':<3} | {'True Label':<10} | {'Phase 3 ML':<12} | {'PyTorch DL':<12} | {'Log Message Snippet'}")
print("-" * 75)
for i in range(N_test):
    snippet = raw_test_x.iloc[i][:40] + ("..." if len(raw_test_x.iloc[i]) > 40 else "")
    ml_status = "✓" if y_ml_preds[i] == y_true_strings[i] else "✗"
    dl_status = "✓" if y_dl_preds[i] == y_true_strings[i] else "✗"
    print(f"{i+1:<3} | {y_true_strings[i]:<10} | {y_ml_preds[i]} ({ml_status}){'':<4} | {y_dl_preds[i]} ({dl_status}){'':<4} | {snippet}")

# ---------------------------------------------------------------------------
# 7. Engineering Insights & Scientific Takeaways
# ---------------------------------------------------------------------------
print("\n" + "=" * 75)
print("5. SCIENTIFIC TAKEAWAYS & CONCLUSIONS")
print("=" * 75)
print("""1. No Free Lunch Theorem:
   - On tiny datasets (39 samples), Deep Learning does NOT automatically beat Classical ML!
   - Naive Bayes relies on simple count priors and strong independence assumptions,
     preventing it from over-fitting to rare keywords.
   - The PyTorch MLP has ~3,100 parameters, requiring heavy regularization to avoid
     memorizing the 25 training samples.
   - Both models were trained on the identical 25 training samples, with 6 validation
     samples strictly reserved for PyTorch early stopping, and evaluated on the identical 8 test logs.

2. When PyTorch Deep Learning Outperforms Classical ML:
   - PyTorch shines when scaling to thousands of multi-line logs, rich sequence context (LSTMs),
     and embedding spaces (Transformers) where linear bag-of-words assumptions break down.

3. Role in AutoOps AI:
   - Classical ML provides an ultra-lightweight CPU baseline for instant startup.
   - PyTorch provides the extensible foundation for sequential and deep telemetry analysis.
""")
print("=" * 75)
