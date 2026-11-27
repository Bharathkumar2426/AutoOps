"""evaluate_lstm.py - Comprehensive Evaluation of PyTorch LSTM Log Classifier.

AutoOps AI – Sequence Learning: Evaluation & Error Analysis

This module implements:
1. Loading the serialized LSTM model checkpoint (outputs/lstm_log_classifier.pt)
   and vocabulary artifact (outputs/log_vocab.json).
2. Generating predictions on the untouched held-out test dataset (8 logs).
3. Calculating Accuracy, Weighted Precision, Weighted Recall, and Weighted F1-Score.
4. Displaying scikit-learn's classification_report() across INFO, WARNING, ERROR.
5. Generating and saving the Confusion Matrix heatmap to outputs/lstm_confusion_matrix.png.
6. Sample-by-sample post-mortem analysis (correct vs. misclassified examples).
7. Transparently documenting small-sample statistical limitations.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sequence_pipeline import (
    prepare_log_sequences,
    OUTPUTS_DIR,
    VOCAB_PATH,
    CLASS_TO_IDX,
    IDX_TO_CLASS
)
from lstm_model import LogClassifierLSTM

CHECKPOINT_PATH = OUTPUTS_DIR / "lstm_log_classifier.pt"
CM_PLOT_PATH = OUTPUTS_DIR / "lstm_confusion_matrix.png"
EVAL_REPORT_PATH = OUTPUTS_DIR / "lstm_evaluation_report.json"

CLASSES = ["INFO", "WARNING", "ERROR"]


def evaluate_lstm():
    print("=" * 80)
    print("AUTOOPS AI – PYTORCH LSTM LOG CLASSIFIER EVALUATION")
    print("=" * 80)

    # 1. Verification of Checkpoints
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"LSTM checkpoint not found at: {CHECKPOINT_PATH}\n"
            "Please run 'py -3.12 deep_learning/sequence_learning/train_lstm.py' first."
        )
    if not VOCAB_PATH.exists():
        raise FileNotFoundError(
            f"Vocabulary artifact not found at: {VOCAB_PATH}\n"
            "Please run 'py -3.12 deep_learning/sequence_learning/train_lstm.py' first."
        )

    # 2. Prepare Data (Untouched Held-Out Test Set)
    print("\n--- 1. LOADING ARTIFACTS & ISOLATED TEST DATASET ---")
    pipeline, train_loader, val_loader, test_loader, (raw_test_x, raw_test_y, X_test_tensor, y_test_tensor), _, _ = prepare_log_sequences(random_state=42)

    vocab_size = len(pipeline.vocab)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loaded Vocabulary   : {VOCAB_PATH.name} ({vocab_size} tokens)")
    print(f"Evaluation Device   : {device.type.upper()}")
    print(f"Test Logs Evaluated : {len(raw_test_x)} samples (quarantined test set)")
    print(f"Test Class Counts   : {pd.Series(raw_test_y.values).value_counts().to_dict()}")

    # 3. Load Trained Model Checkpoint
    model = LogClassifierLSTM(
        vocab_size=vocab_size,
        embedding_dim=32,
        hidden_dim=24,
        num_classes=3,
        dropout_p=0.30
    ).to(device)

    state_dict = torch.load(CHECKPOINT_PATH, weights_only=True, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"✓ Reconstructed LogClassifierLSTM and loaded weights from: {CHECKPOINT_PATH.name}")

    # 4. Run Evaluation Forward Pass
    print("\n--- 2. RUNNING INFERENCE ON HELD-OUT TEST DATA ---")
    with torch.no_grad():
        X_test_dev = X_test_tensor.to(device)
        logits = model(X_test_dev)
        raw_probs = torch.softmax(logits, dim=-1).cpu().numpy()
        pred_indices = np.argmax(raw_probs, axis=1)

    y_true_indices = y_test_tensor.numpy()
    pred_labels = [IDX_TO_CLASS[idx] for idx in pred_indices]
    true_labels = [IDX_TO_CLASS[idx] for idx in y_true_indices]

    # 5. Compute Classification Metrics
    acc = accuracy_score(y_true_indices, pred_indices) * 100.0
    prec = precision_score(y_true_indices, pred_indices, average="weighted", zero_division=0)
    rec = recall_score(y_true_indices, pred_indices, average="weighted", zero_division=0)
    f1 = f1_score(y_true_indices, pred_indices, average="weighted", zero_division=0)

    print("\n--- 3. CLASSIFICATION REPORT ---")
    report_text = classification_report(true_labels, pred_labels, labels=CLASSES, zero_division=0)
    print(report_text)

    print(f"Overall Test Accuracy : {acc:.2f}%")
    print(f"Weighted Precision     : {prec:.4f}")
    print(f"Weighted Recall        : {rec:.4f}")
    print(f"Weighted F1-Score      : {f1:.4f}")

    # 6. Confusion Matrix
    print("\n--- 4. CONFUSION MATRIX ---")
    cm = confusion_matrix(true_labels, pred_labels, labels=CLASSES)
    cm_df = pd.DataFrame(cm, index=[f"Actual_{c}" for c in CLASSES], columns=[f"Pred_{c}" for c in CLASSES])
    print(cm_df)

    # Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"PyTorch LSTM Log Classifier Confusion Matrix\nAccuracy: {acc:.1f}% | Weighted F1: {f1:.3f}", fontsize=11)
    plt.tight_layout()
    plt.savefig(CM_PLOT_PATH, dpi=160)
    plt.close(fig)
    print(f"✓ Saved Confusion Matrix plot to: {CM_PLOT_PATH}")

    # 7. Sample-by-Sample Analysis
    print("\n--- 5. SAMPLE-BY-SAMPLE PREDICTION POST-MORTEM ---")
    correct_count = 0
    incorrect_count = 0

    results_list = []
    for i in range(len(raw_test_x)):
        msg = raw_test_x.iloc[i]
        actual = true_labels[i]
        pred = pred_labels[i]
        probs = raw_probs[i]
        is_correct = (actual == pred)

        if is_correct:
            correct_count += 1
            status_icon = "✓"
        else:
            incorrect_count += 1
            status_icon = "✗"

        prob_str = ", ".join([f"{c}: {probs[idx]*100:.1f}%" for idx, c in enumerate(CLASSES)])
        print(f"[{status_icon}] Sample {i+1} | True: [{actual:<7}] | Pred: [{pred:<7}] (Raw Softmax: {probs[pred_indices[i]]*100:5.1f}%)")
        print(f"    Message: \"{msg}\"")
        print(f"    Raw Output Probabilities: [{prob_str}]")

        results_list.append({
            "message": msg,
            "true_label": actual,
            "pred_label": pred,
            "is_correct": is_correct,
            "probabilities": {CLASSES[idx]: float(probs[idx]) for idx in range(len(CLASSES))}
        })

    print(f"\nSummary: {correct_count} Correct, {incorrect_count} Misclassified out of {len(raw_test_x)} test samples.")

    # 8. Save Evaluation Report to JSON
    report_dict = {
        "model_type": "LogClassifierLSTM",
        "num_test_samples": len(raw_test_x),
        "metrics": {
            "accuracy": acc,
            "weighted_precision": float(prec),
            "weighted_recall": float(rec),
            "weighted_f1": float(f1)
        },
        "confusion_matrix": cm.tolist(),
        "sample_predictions": results_list,
        "note": "Confidence scores represent raw softmax probabilities and are uncalibrated."
    }
    with open(EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)
    print(f"✓ Saved detailed evaluation report to: {EVAL_REPORT_PATH}")

    # 9. Statistical Limitations
    print("\n" + "=" * 80)
    print("6. CRITICAL STATISTICAL LIMITATIONS")
    print("=" * 80)
    print("""1. Microscopic Held-Out Test Set (N = 8):
   - With 8 test instances, each individual sample accounts for 12.5% of total accuracy.
   - Confidence intervals on 8 samples are necessarily wide.
2. Uncalibrated Softmax Probabilities:
   - Softmax scores reflect relative output magnitude rather than true posterior probabilities.
3. Over-parameterization on Small Corpuses:
   - Neural architectures like LSTMs thrive on thousands of logs. On 25 training samples,
     recurrent models are prone to high variance unless heavily regularized.
""")
    print("=" * 80)


if __name__ == "__main__":
    evaluate_lstm()
