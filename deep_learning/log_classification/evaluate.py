"""evaluate.py - Comprehensive Evaluation of PyTorch Log Classifier.

AutoOps AI – Deep Learning: Log Classification

This script demonstrates:
1. Loading the serialized PyTorch model checkpoint and text preprocessor.
2. Generating predictions on the held-out unseen test dataset (8 logs).
3. Calculating Accuracy, Weighted Precision, Recall, and F1-score.
4. Displaying scikit-learn classification_report().
5. Generating and visualizing the Confusion Matrix (outputs/confusion_matrix.png).
6. Conducting an incorrect prediction post-mortem (analyzing failure modes).
7. Transparently documenting the statistical limitations of an 8-sample test set.
"""

from pathlib import Path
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

from preprocessing import LogTextPreprocessor, prepare_log_data, PREPROCESSOR_PATH, IDX_TO_CLASS
from model import LogClassifierMLP

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = OUTPUTS_DIR / "log_classifier_pytorch.pt"
CM_PLOT_PATH = OUTPUTS_DIR / "confusion_matrix.png"

CLASSES = ["INFO", "WARNING", "ERROR"]

print("=" * 75)
print("AUTOOPS AI – PYTORCH LOG CLASSIFICATION MODEL EVALUATION")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Loading Model and Test Data
# ---------------------------------------------------------------------------
print("\n--- 1. LOADING ARTIFACTS AND UNSEEN TEST DATA ---")

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(f"Model checkpoint not found at {CHECKPOINT_PATH}. Please run train.py first.")

if not PREPROCESSOR_PATH.exists():
    raise FileNotFoundError(f"Preprocessor artifact not found at {PREPROCESSOR_PATH}. Please run train.py first.")

# Load preprocessor artifact
preprocessor = LogTextPreprocessor.load(PREPROCESSOR_PATH)
vocab_dim = len(preprocessor.vectorizer.vocabulary_)

# Load model architecture and checkpoint
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LogClassifierMLP(input_dim=vocab_dim, num_classes=3).to(device)
model.load_state_dict(torch.load(CHECKPOINT_PATH, weights_only=True, map_location=device))
model.eval()

print(f"Loaded Preprocessor : {PREPROCESSOR_PATH.name} (Vocab Dim: {vocab_dim})")
print(f"Loaded Model Checkpoint: {CHECKPOINT_PATH.name}")
print(f"Evaluation Device   : {device.type.upper()}")

# Prepare exact same test split (untouched 8 test samples)
_, _, _, _, (raw_test_x, raw_test_y, X_test_tensor, y_test_tensor), _, _ = prepare_log_data(random_state=42)

print(f"Evaluating on {len(X_test_tensor)} unseen test logs.")
print(f"Test Class Counts   : {pd.Series(raw_test_y.values).value_counts().to_dict()}")

# ---------------------------------------------------------------------------
# 2. Model Inference on Test Set
# ---------------------------------------------------------------------------
with torch.no_grad():
    X_test_device = X_test_tensor.to(device)
    raw_logits = model(X_test_device)
    probabilities = torch.softmax(raw_logits, dim=-1).cpu().numpy()
    pred_indices = np.argmax(probabilities, axis=1)

y_true_indices = y_test_tensor.numpy()
pred_labels = [IDX_TO_CLASS[idx] for idx in pred_indices]
true_labels = [IDX_TO_CLASS[idx] for idx in y_true_indices]

# ---------------------------------------------------------------------------
# 3. Computing Evaluation Metrics
# ---------------------------------------------------------------------------
print("\n--- 2. CLASSIFICATION REPORT ---")
acc = accuracy_score(y_true_indices, pred_indices)
prec = precision_score(y_true_indices, pred_indices, average="weighted", zero_division=0)
rec = recall_score(y_true_indices, pred_indices, average="weighted", zero_division=0)
f1 = f1_score(y_true_indices, pred_indices, average="weighted", zero_division=0)

report_text = classification_report(
    true_labels, pred_labels, labels=CLASSES, zero_division=0
)
print(report_text)

print(f"Overall Test Accuracy : {acc * 100:.2f}%")
print(f"Weighted Precision     : {prec:.4f}")
print(f"Weighted Recall        : {rec:.4f}")
print(f"Weighted F1-Score      : {f1:.4f}")

# ---------------------------------------------------------------------------
# 4. Confusion Matrix Generation and Visualization
# ---------------------------------------------------------------------------
print("\n--- 3. CONFUSION MATRIX ---")
cm = confusion_matrix(true_labels, pred_labels, labels=CLASSES)
cm_df = pd.DataFrame(cm, index=[f"Actual_{c}" for c in CLASSES], columns=[f"Pred_{c}" for c in CLASSES])
print(cm_df)

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"PyTorch Log Classifier Confusion Matrix\nAccuracy: {acc*100:.1f}% | Weighted F1: {f1:.3f}", fontsize=11)

plt.tight_layout()
plt.savefig(CM_PLOT_PATH, dpi=160)
plt.close(fig)
print(f"\nSaved Confusion Matrix plot to: {CM_PLOT_PATH}")

# ---------------------------------------------------------------------------
# 5. Incorrect Prediction Post-Mortem
# ---------------------------------------------------------------------------
print("\n--- 4. INCORRECT PREDICTION POST-MORTEM ---")
incorrect_count = 0
for i in range(len(raw_test_x)):
    actual = true_labels[i]
    predicted = pred_labels[i]
    if actual != predicted:
        incorrect_count += 1
        msg = raw_test_x.iloc[i]
        probs = probabilities[i]
        prob_str = ", ".join([f"{c}: {probs[idx]*100:.1f}%" for idx, c in enumerate(CLASSES)])
        print(f"\n[Mismatch #{incorrect_count}]")
        print(f"  Log Message : \"{msg}\"")
        print(f"  True Label  : [{actual}]")
        print(f"  Predicted   : [{predicted}] (Confidence: {probs[pred_indices[i]]*100:.1f}%)")
        print(f"  Distribution: [{prob_str}]")

if incorrect_count == 0:
    print("Perfect prediction alignment on this split! No misclassifications.")

# ---------------------------------------------------------------------------
# 6. Honest Statistical Limitations
# ---------------------------------------------------------------------------
print("\n" + "=" * 75)
print("5. CRITICAL STATISTICAL LIMITATIONS")
print("=" * 75)
print("""1. Tiny Test Sample Size (N = 8):
   - With 8 test instances, each correct sample represents 12.5% of total accuracy.
   - True population accuracy cannot be reliably measured on 8 samples.
2. Inherent Over-parameterization:
   - The neural network has over 3,000 parameters trained on only 25 training samples
     (with 6 validation samples quarantined for early stopping).
   - While regularized (Dropout + Weight Decay + Early Stopping), deep networks
     require much larger log corpuses to consistently beat simpler models like Naive Bayes.
3. Production Disclaimer:
   - This model demonstrates successful PyTorch pipeline mechanics, but must not be
     claimed as production-ready without a larger dataset.
""")
print("=" * 75)
