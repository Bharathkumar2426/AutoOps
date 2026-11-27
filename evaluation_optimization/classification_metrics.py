"""classification_metrics.py - Detailed Demonstrations of Classification Evaluation Metrics.

AutoOps AI – Model Evaluation and Optimization

This script demonstrates:
1. Reusable metric engine calculations (Accuracy, Precision, Recall, Specificity, F1-Score).
2. Confusion Matrix formulation and contextual interpretation for software logs.
3. Macro, Micro, and Weighted averaging strategies: mathematical definitions & comparisons.
4. Multiclass One-vs-Rest ROC curves and ROC-AUC computation.
5. Multiclass Precision-Recall curves and Average Precision (PR-AUC).
6. Classification threshold adjustments (e.g. prioritizing ERROR recall).
7. The Class Imbalance Paradox (demonstrating why Accuracy fails on 95% INFO distributions).
8. Persisting diagnostic curves to outputs/roc_pr_curves.png and report to outputs/classification_metrics.json.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics_calculator import (
    confusion_matrix_custom,
    accuracy_custom,
    precision_recall_f1_support,
    specificity_custom,
    roc_curve_binary,
    roc_auc_score_binary,
    precision_recall_curve_binary,
    average_precision_score_binary
)

DATASET_PATH = Path("ml/log_dataset.csv")
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
PLOT_PATH = OUTPUTS_DIR / "roc_pr_curves.png"
REPORT_PATH = OUTPUTS_DIR / "classification_metrics.json"

CLASSES = ["INFO", "WARNING", "ERROR"]


def run_classification_metrics_demonstration():
    print("=" * 80)
    print("AUTOOPS AI – PART 2: CLASSIFICATION EVALUATION METRICS DEMONSTRATION")
    print("=" * 80)

    # 1. Ground Truth and Simulated Realistic Prediction Scenario
    # (Matches our 8-sample held-out test distribution: 3 ERROR, 3 INFO, 2 WARNING)
    y_true = np.array(["ERROR", "ERROR", "ERROR", "INFO", "INFO", "INFO", "WARNING", "WARNING"])
    # 7 correct, 1 misclassification (1 WARNING predicted as ERROR)
    y_pred = np.array(["ERROR", "ERROR", "ERROR", "INFO", "INFO", "INFO", "ERROR", "WARNING"])

    # Probabilities for One-vs-Rest analysis (N=8 x K=3)
    y_probs = np.array([
        [0.05, 0.10, 0.85],  # True: ERROR, Pred: ERROR
        [0.02, 0.08, 0.90],  # True: ERROR, Pred: ERROR
        [0.10, 0.20, 0.70],  # True: ERROR, Pred: ERROR
        [0.88, 0.08, 0.04],  # True: INFO, Pred: INFO
        [0.92, 0.05, 0.03],  # True: INFO, Pred: INFO
        [0.78, 0.15, 0.07],  # True: INFO, Pred: INFO
        [0.15, 0.35, 0.50],  # True: WARNING, Pred: ERROR (Misclassification)
        [0.10, 0.75, 0.15],  # True: WARNING, Pred: WARNING
    ])

    # -------------------------------------------------------------------------
    # 2. Confusion Matrix Calculation
    # -------------------------------------------------------------------------
    cm = confusion_matrix_custom(y_true, y_pred, labels=CLASSES)
    print("\n--- 1. CONFUSION MATRIX (True Classes vs. Predicted Columns) ---")
    print(f"{'True \\ Pred':<12} | {'INFO':<10} | {'WARNING':<10} | {'ERROR':<10}")
    print("-" * 50)
    for i, cls in enumerate(CLASSES):
        print(f"{cls:<12} | {cm[i, 0]:<10} | {cm[i, 1]:<10} | {cm[i, 2]:<10}")

    # -------------------------------------------------------------------------
    # 3. Precision, Recall, Specificity, F1-Score across Averaging Schemes
    # -------------------------------------------------------------------------
    acc = accuracy_custom(y_true, y_pred)
    res_weighted = precision_recall_f1_support(y_true, y_pred, labels=CLASSES, average="weighted")
    res_macro = precision_recall_f1_support(y_true, y_pred, labels=CLASSES, average="macro")
    res_micro = precision_recall_f1_support(y_true, y_pred, labels=CLASSES, average="micro")

    print("\n--- 2. PER-CLASS METRIC BREAKDOWN ---")
    print(f"{'Class':<10} | {'Precision':<10} | {'Recall':<10} | {'Specificity':<12} | {'F1-Score':<10} | {'Support':<8}")
    print("-" * 75)
    for cls in CLASSES:
        metrics = res_weighted["per_class"][cls]
        print(f"{cls:<10} | {metrics['precision'] * 100:<9.1f}% | {metrics['recall'] * 100:<9.1f}% | "
              f"{metrics['specificity'] * 100:<11.1f}% | {metrics['f1_score']:<10.4f} | {metrics['support']:<8}")

    print("\n--- 3. COMPARISON OF AVERAGING STRATEGIES ---")
    print(f"Overall Accuracy: {acc * 100:.2f}%\n")
    print(f"{'Scheme':<12} | {'Precision':<12} | {'Recall':<12} | {'F1-Score':<12} | {'Interpretation'}")
    print("-" * 80)
    print(f"{'Micro':<12} | {res_micro['precision'] * 100:<11.2f}% | {res_micro['recall'] * 100:<11.2f}% | {res_micro['f1_score']:<12.4f} | Equal to overall accuracy in multiclass")
    print(f"{'Macro':<12} | {res_macro['precision'] * 100:<11.2f}% | {res_macro['recall'] * 100:<11.2f}% | {res_macro['f1_score']:<12.4f} | Unweighted mean; weights all classes equally")
    print(f"{'Weighted':<12} | {res_weighted['precision'] * 100:<11.2f}% | {res_weighted['recall'] * 100:<11.2f}% | {res_weighted['f1_score']:<12.4f} | Weighted by class support (samples)")

    # -------------------------------------------------------------------------
    # 4. Multiclass ROC & Precision-Recall Curves
    # -------------------------------------------------------------------------
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#2ca02c", "#ff7f0e", "#d62728"]
    roc_aucs = {}
    pr_aucs = {}

    for idx, (cls, col) in enumerate(zip(CLASSES, colors)):
        binary_true = (y_true == cls).astype(int)
        binary_scores = y_probs[:, idx]

        fpr, tpr, _ = roc_curve_binary(binary_true, binary_scores)
        roc_auc = roc_auc_score_binary(binary_true, binary_scores)
        roc_aucs[cls] = roc_auc

        prec, rec, _ = precision_recall_curve_binary(binary_true, binary_scores)
        pr_auc = average_precision_score_binary(binary_true, binary_scores)
        pr_aucs[cls] = pr_auc

        ax_roc.plot(fpr, tpr, color=col, lw=2.2, label=f"{cls} (AUC = {roc_auc:.3f})")
        ax_pr.plot(rec, prec, color=col, lw=2.2, label=f"{cls} (AP = {pr_auc:.3f})")

    # ROC decoration
    ax_roc.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Chance (AUC=0.50)")
    ax_roc.set_title("Multiclass One-vs-Rest ROC Curves", fontsize=11, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.grid(True, linestyle=":", alpha=0.6)
    ax_roc.legend(loc="lower right")

    # PR decoration
    ax_pr.set_title("Multiclass One-vs-Rest Precision-Recall Curves", fontsize=11, fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.grid(True, linestyle=":", alpha=0.6)
    ax_pr.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=160)
    plt.close(fig)
    print(f"\n✓ Saved ROC and PR Curves to: {PLOT_PATH}")

    # -------------------------------------------------------------------------
    # 5. Class Imbalance Impact (The Accuracy Paradox)
    # -------------------------------------------------------------------------
    print("\n--- 4. THE CLASS IMBALANCE PARADOX ---")
    # Simulate production telemetry: 95 INFO, 4 WARNING, 1 ERROR
    imbalanced_true = np.array(["INFO"] * 95 + ["WARNING"] * 4 + ["ERROR"] * 1)
    # Naive baseline predicting majority class always:
    dummy_pred = np.array(["INFO"] * 100)

    dummy_acc = accuracy_custom(imbalanced_true, dummy_pred)
    dummy_eval = precision_recall_f1_support(imbalanced_true, dummy_pred, labels=CLASSES, average="macro", zero_division=0.0)
    err_recall = dummy_eval["per_class"]["ERROR"]["recall"]

    print("Imbalanced Production Scenario (95% INFO, 4% WARNING, 1% ERROR):")
    print(f"  • Dummy Majority Classifier Accuracy : {dummy_acc * 100:.2f}%  (Appears 'high'!)")
    print(f"  • Macro F1-Score                      : {dummy_eval['macro']['f1_score']:.4f}  (Reveals true failure)")
    print(f"  • Critical ERROR Recall               : {err_recall * 100:.1f}%   (Completely blind to outages!)")
    print("Insight: Accuracy is dangerously misleading in imbalanced settings; F1 and PR-AUC are required.")

    # -------------------------------------------------------------------------
    # 6. Save JSON Report
    # -------------------------------------------------------------------------
    report_data = {
        "dataset_evaluated": "Held-out test simulation (N=8)",
        "accuracy": acc,
        "averaging_comparison": {
            "micro": res_micro,
            "macro": res_macro,
            "weighted": res_weighted
        },
        "roc_aucs": roc_aucs,
        "average_precisions": pr_aucs,
        "class_imbalance_paradox_demonstration": {
            "dummy_accuracy": dummy_acc,
            "dummy_macro_f1": dummy_eval["macro"]["f1_score"],
            "error_recall": err_recall
        }
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    print(f"✓ Saved Full Classification Metrics Report to: {REPORT_PATH}")

    print("\n" + "=" * 80)
    print("CLASSIFICATION METRICS DEMONSTRATION COMPLETE.")
    print("=" * 80)


if __name__ == "__main__":
    run_classification_metrics_demonstration()
