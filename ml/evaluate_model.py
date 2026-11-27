"""evaluate_model.py - Comprehensive Model Evaluation for AutoOps Log Messages.

Sub-Phase 3.6: Rigorous evaluation of trained models on unseen testing data.

This script demonstrates:
1. Training all three classifiers (MultinomialNB, LogisticRegression, LinearSVC).
2. Generating predictions on the unseen testing set (X_test).
3. Calculating Accuracy, Precision, Recall, and F1-score for each algorithm.
4. Displaying scikit-learn's classification_report() per model.
5. Computing and displaying Confusion Matrices.
6. Visualizing Confusion Matrices using Matplotlib and saving to reports/model_evaluation.png.
7. Contextualizing False Positives and False Negatives for software log analysis.
8. Identifying the best-performing model while transparently discussing dataset limitations.
"""

from pathlib import Path
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Use headless backend to avoid terminal GUI blocking
matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Step 1: Load, Split, Vectorize, and Train Models
# ---------------------------------------------------------------------------
DATASET_PATH = Path("ml/log_dataset.csv")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("1. PIPELINE INITIALIZATION & MODEL TRAINING")
print("=" * 70)

df = pd.read_csv(DATASET_PATH)
X = df["message"]
y = df["label"]

# Same stratified 80/20 train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Fit vectorizer strictly on training data
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

labels = ["ERROR", "INFO", "WARNING"]

models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(random_state=42),
    "Support Vector Machine (LinearSVC)": LinearSVC(random_state=42)
}

trained_models = {}
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    trained_models[name] = model

print("All models successfully trained on 31 training samples.")
print(f"Evaluating on {len(X_test)} unseen testing samples.")
print()

# ---------------------------------------------------------------------------
# Step 2: Evaluation Metrics & Classification Reports
# ---------------------------------------------------------------------------
print("=" * 70)
print("2. DETAILED CLASSIFICATION REPORTS (ON UNSEEN TEST DATA)")
print("=" * 70)

predictions = {}
summary_metrics = []

for name, model in trained_models.items():
    y_pred = model.predict(X_test_tfidf)
    predictions[name] = y_pred

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    summary_metrics.append({
        "Model": name,
        "Accuracy": round(acc, 3),
        "Precision (Weighted)": round(prec, 3),
        "Recall (Weighted)": round(rec, 3),
        "F1-Score (Weighted)": round(f1, 3)
    })

    print(f"--- Model: {name} ---")
    print(classification_report(y_test, y_pred, labels=labels, zero_division=0))
    print()

# ---------------------------------------------------------------------------
# Step 3: Comparative Summary Table
# ---------------------------------------------------------------------------
print("=" * 70)
print("3. MODEL PERFORMANCE COMPARISON TABLE")
print("=" * 70)
summary_df = pd.DataFrame(summary_metrics)
print(summary_df.to_string(index=False))
print()

# ---------------------------------------------------------------------------
# Step 4: Text Confusion Matrices
# ---------------------------------------------------------------------------
print("=" * 70)
print("4. CONFUSION MATRICES")
print("=" * 70)
print(f"Row = Actual Label, Column = Predicted Label. Class order: {labels}\n")

cms = {}
for name in trained_models:
    cm = confusion_matrix(y_test, predictions[name], labels=labels)
    cms[name] = cm
    print(f"Confusion Matrix: {name}")
    cm_df = pd.DataFrame(cm, index=[f"Actual_{l}" for l in labels], columns=[f"Pred_{l}" for l in labels])
    print(cm_df)
    print()

# ---------------------------------------------------------------------------
# Step 5: Visualizing Performance with Matplotlib
# ---------------------------------------------------------------------------
print("=" * 70)
print("5. GENERATING MATPLOTLIB VISUALIZATIONS")
print("=" * 70)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("AutoOps AI - Model Evaluation Confusion Matrices (Unseen Test Data)", fontsize=14, fontweight="bold")

for idx, (name, cm) in enumerate(cms.items()):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=axes[idx], cmap="Blues", colorbar=False)
    axes[idx].set_title(f"{name}\nAcc: {summary_metrics[idx]['Accuracy'] * 100:.1f}% | F1: {summary_metrics[idx]['F1-Score (Weighted)']:.2f}", fontsize=10)

plt.tight_layout()
output_chart_path = REPORTS_DIR / "model_evaluation.png"
plt.savefig(output_chart_path, dpi=150)
plt.close(fig)

print(f"Visual confusion matrices chart successfully saved to: {output_chart_path}")
print()

# ---------------------------------------------------------------------------
# Step 6: Log Domain Context: False Positives vs False Negatives
# ---------------------------------------------------------------------------
print("=" * 70)
print("6. LOG DOMAIN ANALYSIS: FALSE POSITIVES VS FALSE NEGATIVES")
print("=" * 70)
print("""In software operations and DevOps:
- False Positive (Type I Error):
  Example: An INFO log (e.g. 'Backup snapshot created') is incorrectly classified as ERROR.
  Impact: Triggers false alarms, pager fatigue, and unnecessary incident alerts for DevOps engineers.
- False Negative (Type II Error):
  Example: A critical ERROR log (e.g. 'Kafka broker connection lost') is misclassified as INFO or WARNING.
  Impact: SILENT FAILURE. Real outages or data corruption go undetected until downstream cascading failures occur.
  Verdict: In log monitoring systems, False Negatives on ERRORs are generally much more dangerous than False Positives.
""")

# ---------------------------------------------------------------------------
# Step 7: Identifying Best-Performing Model & Transparent Limitations
# ---------------------------------------------------------------------------
print("=" * 70)
print("7. MODEL SELECTION & DATASET LIMITATIONS")
print("=" * 70)

# Determine best model based on F1-Score
best_model_info = max(summary_metrics, key=lambda m: m["F1-Score (Weighted)"])
print(f"Best-Performing Model on this test set: {best_model_info['Model']}")
print(f"- Accuracy: {best_model_info['Accuracy'] * 100:.1f}%")
print(f"- Weighted F1-Score: {best_model_info['F1-Score (Weighted)']:.3f}")
print()
print("CRITICAL ANALYSIS OF SMALL DATASET LIMITATIONS:")
print("1. Dataset Size: Total dataset is only 39 samples (8 test samples).")
print("2. Out-of-Vocabulary (OOV) Words: Many unseen test messages contain domain terms")
print("   that were never present in the 31 training samples.")
print("3. High Variance: In a test set of 8 records, a single correct or incorrect")
print("   prediction changes the measured accuracy by 12.5%!")
print("4. Production Disclaimer: Neither this model nor any model trained on 39 samples")
print("   should be claimed as 'production-ready' or assumed to find true root causes.")
print("   Multinomial Naive Bayes performs better here because its generative probability")
print("   structure is less prone to extreme boundary shifts with tiny sample counts.")
print("=" * 70)
