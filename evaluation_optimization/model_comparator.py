"""model_comparator.py - Fair Multi-Model Comparative Benchmark.

AutoOps AI – Model Evaluation and Optimization

This module implements a rigorous, fair comparison across:
1. Baseline Machine Learning: Multinomial Naive Bayes (trained temporarily on 25 train samples).
2. Deep Learning MLP: LogClassifierMLP (evaluated on the 8 held-out test samples).
3. Sequence Learning LSTM: LogClassifierLSTM (evaluated on the 8 held-out test samples).
4. Autoencoder Anomaly Detector: LogAutoencoder (evaluated separately on its 26 anomaly test samples).

Mandatory Fairness Principles:
- All 3 classification models share the identical 25-sample training split and 8-sample held-out test split.
- The original Phase 3 model artifact is NOT overwritten or modified.
- The Autoencoder is evaluated SEPARATELY using task-appropriate anomaly metrics (ROC-AUC, Anomaly Recall),
  never artificially forced into a multiclass classification ranking.
- Generates structured JSON report to outputs/model_comparison_report.json.
"""

from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
import torch
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer

import sys
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "deep_learning" / "log_classification"))
sys.path.insert(0, str(BASE_DIR / "deep_learning" / "sequence_learning"))
sys.path.insert(0, str(BASE_DIR / "deep_learning" / "anomaly_detection"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing import LogTextPreprocessor, prepare_log_data
from model import LogClassifierMLP
from sequence_pipeline import prepare_log_sequences
from lstm_model import LogClassifierLSTM
from anomaly_pipeline import prepare_anomaly_datasets
from autoencoder_model import LogAutoencoder
from metrics_calculator import (
    accuracy_custom,
    precision_recall_f1_support,
    confusion_matrix_custom,
    roc_auc_score_binary
)

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = OUTPUTS_DIR / "model_comparison_report.json"

MLP_CKPT = BASE_DIR / "deep_learning" / "log_classification" / "outputs" / "log_classifier_pytorch.pt"
LSTM_CKPT = BASE_DIR / "deep_learning" / "sequence_learning" / "outputs" / "lstm_log_classifier.pt"
AE_CKPT = BASE_DIR / "deep_learning" / "anomaly_detection" / "outputs" / "log_autoencoder.pt"
AE_THRESH = BASE_DIR / "deep_learning" / "anomaly_detection" / "outputs" / "anomaly_threshold.json"

CLASSES = ["INFO", "WARNING", "ERROR"]


def measure_latency_ms(predict_fn, sample_input, repetitions=500):
    """Measures average per-sample inference latency in milliseconds."""
    # Warmup
    for _ in range(20):
        predict_fn(sample_input)
    t0 = time.perf_counter()
    for _ in range(repetitions):
        predict_fn(sample_input)
    t1 = time.perf_counter()
    return float(((t1 - t0) / repetitions) * 1000.0)


def run_model_comparison():
    print("=" * 85)
    print("AUTOOPS AI – PART 4: FAIR MULTI-MODEL COMPARATIVE BENCHMARK")
    print("=" * 85)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmark Device: {device.type.upper()}")

    # -------------------------------------------------------------------------
    # 1. Dataset Retrieval (25 Train, 6 Val, 8 Held-Out Test)
    # -------------------------------------------------------------------------
    print("\n--- 1. RETRIEVING IDENTICAL HELD-OUT TEST DATASET ---")
    _, _, _, _, (raw_test_x, raw_test_y, X_test_tensor, y_test_tensor), (raw_train_x, raw_train_y, _, _), _ = prepare_log_data(random_state=42)

    seq_pipeline, _, _, _, (_, _, X_test_seq, y_test_seq), _, _ = prepare_log_sequences(random_state=42)

    N_test = len(raw_test_x)
    y_true_str = raw_test_y.values
    y_true_idx = y_test_tensor.numpy()
    print(f"Held-Out Test Logs : {N_test} samples (Strictly quarantined)")
    print(f"Test Class Balance : {pd.Series(y_true_str).value_counts().to_dict()}")

    # -------------------------------------------------------------------------
    # 2. Model 1: Fair Naive Bayes Baseline (Trained temporarily on 25 train samples)
    # -------------------------------------------------------------------------
    print("\n--- 2. MODEL 1: FAIR NAIVE BAYES BASELINE (25 Training Samples) ---")
    temp_vec = TfidfVectorizer()
    X_tr_vec = temp_vec.fit_transform(raw_train_x)
    nb_model = MultinomialNB()
    nb_model.fit(X_tr_vec, raw_train_y)

    X_te_vec = temp_vec.transform(raw_test_x)
    nb_preds_str = nb_model.predict(X_te_vec)
    nb_acc = accuracy_custom(y_true_str, nb_preds_str)
    nb_metrics = precision_recall_f1_support(y_true_str, nb_preds_str, labels=CLASSES, average="weighted")
    nb_macro = precision_recall_f1_support(y_true_str, nb_preds_str, labels=CLASSES, average="macro")

    single_nb_x = temp_vec.transform([raw_test_x.iloc[0]])
    nb_latency = measure_latency_ms(lambda x: nb_model.predict(x), single_nb_x)
    nb_params = int(nb_model.feature_log_prob_.size + nb_model.class_log_prior_.size)

    # -------------------------------------------------------------------------
    # 3. Model 2: PyTorch MLP Classifier (LogClassifierMLP)
    # -------------------------------------------------------------------------
    print("\n--- 3. MODEL 2: PYTORCH DEEP LEARNING (LogClassifierMLP) ---")
    mlp_preprocessor = LogTextPreprocessor.load(BASE_DIR / "deep_learning" / "log_classification" / "outputs" / "text_preprocessor.joblib")
    vocab_dim = len(mlp_preprocessor.vectorizer.vocabulary_)
    mlp_model = LogClassifierMLP(input_dim=vocab_dim, num_classes=3).to(device)
    mlp_model.load_state_dict(torch.load(MLP_CKPT, weights_only=True, map_location=device))
    mlp_model.eval()

    with torch.no_grad():
        mlp_logits = mlp_model(X_test_tensor.to(device))
        mlp_preds_idx = torch.argmax(mlp_logits, dim=-1).cpu().numpy()

    mlp_preds_str = np.array([CLASSES[i] for i in mlp_preds_idx])
    mlp_acc = accuracy_custom(y_true_str, mlp_preds_str)
    mlp_metrics = precision_recall_f1_support(y_true_str, mlp_preds_str, labels=CLASSES, average="weighted")
    mlp_macro = precision_recall_f1_support(y_true_str, mlp_preds_str, labels=CLASSES, average="macro")

    single_mlp_x = X_test_tensor[0:1].to(device)
    mlp_latency = measure_latency_ms(lambda x: mlp_model(x), single_mlp_x)
    mlp_params = mlp_model.count_parameters()["total"]
    mlp_size = MLP_CKPT.stat().st_size

    # -------------------------------------------------------------------------
    # 4. Model 3: PyTorch LSTM Sequence Classifier (LogClassifierLSTM)
    # -------------------------------------------------------------------------
    print("\n--- 4. MODEL 3: PYTORCH SEQUENCE MODEL (LogClassifierLSTM) ---")
    lstm_vocab_size = len(seq_pipeline.vocab)
    lstm_model = LogClassifierLSTM(vocab_size=lstm_vocab_size, embedding_dim=32, hidden_dim=24, num_classes=3).to(device)
    lstm_model.load_state_dict(torch.load(LSTM_CKPT, weights_only=True, map_location=device))
    lstm_model.eval()

    with torch.no_grad():
        lstm_logits = lstm_model(X_test_seq.to(device))
        lstm_preds_idx = torch.argmax(lstm_logits, dim=-1).cpu().numpy()

    lstm_preds_str = np.array([CLASSES[i] for i in lstm_preds_idx])
    lstm_acc = accuracy_custom(y_true_str, lstm_preds_str)
    lstm_metrics = precision_recall_f1_support(y_true_str, lstm_preds_str, labels=CLASSES, average="weighted")
    lstm_macro = precision_recall_f1_support(y_true_str, lstm_preds_str, labels=CLASSES, average="macro")

    single_lstm_x = X_test_seq[0:1].to(device)
    lstm_latency = measure_latency_ms(lambda x: lstm_model(x), single_lstm_x)
    lstm_params = lstm_model.count_parameters()["total"]
    lstm_size = LSTM_CKPT.stat().st_size

    # -------------------------------------------------------------------------
    # 5. Display Fair Classification Comparison
    # -------------------------------------------------------------------------
    print("\n" + "=" * 85)
    print("FAIR CLASSIFICATION BENCHMARK TABLE (EVALUATED ON IDENTICAL 8 HELD-OUT TEST LOGS)")
    print("=" * 85)
    header = f"{'Model':<24} | {'Accuracy':<10} | {'Weighted F1':<12} | {'Macro F1':<10} | {'Latency (ms)':<13} | {'Parameters':<11} | {'Size'}"
    print(header)
    print("-" * 85)
    print(f"{'1. Multinomial Naive Bayes':<24} | {nb_acc * 100:<9.2f}% | {nb_metrics['weighted']['f1_score']:<12.4f} | {nb_macro['macro']['f1_score']:<10.4f} | {nb_latency:<13.4f} | {nb_params:<11,} | In-memory")
    print(f"{'2. PyTorch MLP Classifier':<24} | {mlp_acc * 100:<9.2f}% | {mlp_metrics['weighted']['f1_score']:<12.4f} | {mlp_macro['macro']['f1_score']:<10.4f} | {mlp_latency:<13.4f} | {mlp_params:<11,} | {mlp_size / 1024:.1f} KB")
    print(f"{'3. PyTorch LSTM Classifier':<24} | {lstm_acc * 100:<9.2f}% | {lstm_metrics['weighted']['f1_score']:<12.4f} | {lstm_macro['macro']['f1_score']:<10.4f} | {lstm_latency:<13.4f} | {lstm_params:<11,} | {lstm_size / 1024:.1f} KB")
    print("=" * 85)

    # -------------------------------------------------------------------------
    # 6. SEPARATE EVALUATION: Autoencoder Anomaly Detector (Phase 4.6)
    # -------------------------------------------------------------------------
    print("\n--- 5. SEPARATE BENCHMARK: AUTOENCODER ANOMALY DETECTOR ---")
    print("Task Separation: The Autoencoder is an unsupervised anomaly detector predicting")
    print("normal vs. anomaly status via reconstruction error MSE, NOT multiclass log categorization.")

    ae_projector, _, _, ae_eval_data = prepare_anomaly_datasets(random_state=42)
    ae_model = LogAutoencoder(input_dim=32, hidden_dim=20, latent_dim=8).to(device)
    ae_model.load_compatible_checkpoint(AE_CKPT, device=device)
    ae_model.eval()

    with open(AE_THRESH, "r", encoding="utf-8") as f:
        thresh_data = json.load(f)
    tau_recon = float(thresh_data["calibrated_threshold"])

    # 2 Normal, 24 Anomalous test logs
    norm_te_t = ae_eval_data["norm_test_tensor"].to(device)
    anom_te_t = ae_eval_data["anom_test_tensor"].to(device)

    norm_scores = ae_model.compute_reconstruction_error(norm_te_t).cpu().numpy()
    anom_scores = ae_model.compute_reconstruction_error(anom_te_t).cpu().numpy()

    all_scores = np.concatenate([norm_scores, anom_scores])
    all_true_binary = np.array([0] * len(norm_scores) + [1] * len(anom_scores))
    all_preds_binary = (all_scores > tau_recon).astype(int)

    ae_acc = float(np.mean(all_true_binary == all_preds_binary))
    ae_tp = int(np.sum((all_preds_binary == 1) & (all_true_binary == 1)))
    ae_rec = float(ae_tp / np.sum(all_true_binary == 1))
    ae_prec = float(ae_tp / np.sum(all_preds_binary == 1)) if np.sum(all_preds_binary == 1) > 0 else 0.0
    ae_roc_auc = roc_auc_score_binary(all_true_binary, all_scores)

    single_ae_x = norm_te_t[0:1]
    ae_latency = measure_latency_ms(lambda x: ae_model.compute_reconstruction_error(x), single_ae_x)
    ae_params = ae_model.count_parameters()["total"]
    ae_size = AE_CKPT.stat().st_size

    print(f"\nAutoencoder Anomaly Metrics (26 Quarantined Test Logs: 2 Normal, 24 Anomaly):")
    print(f"  • Task Formulation        : Unsupervised Out-Of-Distribution Anomaly Detection")
    print(f"  • Reconstruction Threshold : tau = {tau_recon:.6f} (Statistical Reference Baseline)")
    print(f"  • Detection Recall         : {ae_rec * 100:.2f}% ({ae_tp} / 24 detected)")
    print(f"  • Detection Precision      : {ae_prec * 100:.2f}%")
    print(f"  • Anomaly ROC-AUC          : {ae_roc_auc:.4f}")
    print(f"  • Inference Latency        : {ae_latency:.4f} ms per sample")
    print(f"  • Parameters / File Size   : {ae_params:,} params ({ae_size / 1024:.1f} KB)")
    print("=" * 85)

    # -------------------------------------------------------------------------
    # 7. Persist JSON Comparison Report
    # -------------------------------------------------------------------------
    report_payload = {
        "benchmark_metadata": {
            "dataset": "ml/log_dataset.csv (39 records)",
            "classification_test_size": N_test,
            "anomaly_test_size": len(all_true_binary),
            "execution_device": device.type.upper()
        },
        "classification_models": {
            "multinomial_naive_bayes": {
                "accuracy": float(nb_acc),
                "weighted_f1": float(nb_metrics["weighted"]["f1_score"]),
                "macro_f1": float(nb_macro["macro"]["f1_score"]),
                "latency_ms": nb_latency,
                "parameters": nb_params,
                "disk_size_bytes": None
            },
            "pytorch_mlp": {
                "accuracy": float(mlp_acc),
                "weighted_f1": float(mlp_metrics["weighted"]["f1_score"]),
                "macro_f1": float(mlp_macro["macro"]["f1_score"]),
                "latency_ms": mlp_latency,
                "parameters": mlp_params,
                "disk_size_bytes": mlp_size
            },
            "pytorch_lstm": {
                "accuracy": float(lstm_acc),
                "weighted_f1": float(lstm_metrics["weighted"]["f1_score"]),
                "macro_f1": float(lstm_macro["macro"]["f1_score"]),
                "latency_ms": lstm_latency,
                "parameters": lstm_params,
                "disk_size_bytes": lstm_size
            }
        },
        "anomaly_detection_model": {
            "model_name": "LogAutoencoder",
            "task_type": "Unsupervised Anomaly Detection",
            "evaluation_note": "Evaluated separately on anomaly detection metrics; not ranked against classifiers.",
            "threshold_recon": tau_recon,
            "anomaly_recall": ae_rec,
            "anomaly_precision": ae_prec,
            "roc_auc": ae_roc_auc,
            "latency_ms": ae_latency,
            "parameters": ae_params,
            "disk_size_bytes": ae_size
        }
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    print(f"\n✓ Saved Multi-Model Benchmark Report to: {REPORT_PATH}")
    print("=" * 85)


if __name__ == "__main__":
    run_model_comparison()
