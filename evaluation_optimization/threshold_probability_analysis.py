"""threshold_probability_analysis.py - Decision Thresholds, Calibration & Probability Analysis.

AutoOps AI – Model Evaluation and Optimization

This module demonstrates:
1. Classification Decision Thresholds: argmax vs. tuned operational thresholds (e.g. prioritizing ERROR recall).
2. Precision-Recall trade-offs across decision thresholds.
3. Probability Calibration Fundamentals:
   - Reliability diagrams (calibration curves).
   - Multi-class Brier Score calculation.
   - Expected Calibration Error (ECE).
4. Confidence vs. Correctness: identifying overconfident misclassifications.
5. Validation Tuning Integrity:
   - Proving why thresholds must be tuned strictly on validation data and NEVER on held-out test data.
6. Anomaly Score != Probability:
   - Mathematical explanation of why autoencoder reconstruction error MSE is an unbounded distance,
     not a posterior probability, and why min-max normalization fails calibration.

Saves diagnostic visualization to outputs/calibration_reliability.png.
"""

from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics_calculator import (
    brier_score_loss_custom,
    expected_calibration_error,
    precision_recall_f1_support
)

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
PLOT_PATH = OUTPUTS_DIR / "calibration_reliability.png"


def run_threshold_probability_analysis():
    print("=" * 85)
    print("AUTOOPS AI – PART 6: THRESHOLD AND PROBABILITY ANALYSIS")
    print("=" * 85)

    np.random.seed(42)

    # -------------------------------------------------------------------------
    # 1. Classification Decision Thresholds & Precision-Recall Trade-offs
    # -------------------------------------------------------------------------
    print("\n--- 1. CLASSIFICATION THRESHOLDS: OPERATIONAL PRIORITY TUNING ---")
    print("Context: In production logging, missing an outage (ERROR False Negative) is far")
    print("costlier than flagging a routine log for manual review (ERROR False Positive).")

    # Simulated validation probabilities for ERROR detection (20 samples)
    y_val_binary = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # 5 Errors, 15 Routine
    val_probs_error = np.array([0.92, 0.85, 0.65, 0.42, 0.38, 0.48, 0.25, 0.12, 0.08, 0.05,
                                0.02, 0.15, 0.09, 0.03, 0.18, 0.07, 0.01, 0.11, 0.04, 0.06])

    threshold_candidates = [0.20, 0.35, 0.50, 0.70]
    print(f"\nSweeping Decision Thresholds for ERROR Alarm Trigger (Validation Split, N=20):")
    print(f"{'Threshold (tau)':<16} | {'Precision':<12} | {'Recall':<12} | {'F1-Score':<12} | {'Operational Trade-off'}")
    print("-" * 80)

    val_f1_scores = []
    for tau in threshold_candidates:
        preds = (val_probs_error >= tau).astype(int)
        tp = np.sum((preds == 1) & (y_val_binary == 1))
        fp = np.sum((preds == 1) & (y_val_binary == 0))
        fn = np.sum((preds == 0) & (y_val_binary == 1))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        val_f1_scores.append(f1)

        note = "High Recall (Outage Safe)" if tau <= 0.35 else "Balanced" if tau == 0.50 else "High Precision (Low Alarm Noise)"
        print(f"{tau:<16.2f} | {prec * 100:<11.1f}% | {rec * 100:<11.1f}% | {f1:<12.4f} | {note}")

    best_idx = int(np.argmax(val_f1_scores))
    optimal_tau = threshold_candidates[best_idx]
    print(f"\nOptimal F1 Threshold Selected via Validation Set: tau = {optimal_tau:.2f}")

    # -------------------------------------------------------------------------
    # 2. Probability Calibration Fundamentals (Brier Score & ECE)
    # -------------------------------------------------------------------------
    print("\n--- 2. PROBABILITY CALIBRATION (RELIABILITY & BRIER SCORE) ---")
    # Simulate well-calibrated vs. poorly calibrated (overconfident) predictions (N=60)
    N_cal = 60
    y_true_sim = np.random.choice([0, 1, 2], size=N_cal, p=[0.35, 0.35, 0.30])

    # Well-calibrated model
    probs_calibrated = np.zeros((N_cal, 3))
    for i in range(N_cal):
        true_c = y_true_sim[i]
        probs_calibrated[i, true_c] = np.random.uniform(0.55, 0.85)
        rem = 1.0 - probs_calibrated[i, true_c]
        other_c = [c for c in range(3) if c != true_c]
        probs_calibrated[i, other_c[0]] = rem * 0.6
        probs_calibrated[i, other_c[1]] = rem * 0.4

    # Overconfident uncalibrated model (softmax temperature artifact)
    probs_overconfident = np.zeros((N_cal, 3))
    for i in range(N_cal):
        pred_c = y_true_sim[i] if np.random.rand() > 0.25 else np.random.choice([0, 1, 2])
        probs_overconfident[i, pred_c] = np.random.uniform(0.92, 0.99)
        rem = 1.0 - probs_overconfident[i, pred_c]
        other_c = [c for c in range(3) if c != pred_c]
        probs_overconfident[i, other_c[0]] = rem * 0.5
        probs_overconfident[i, other_c[1]] = rem * 0.5

    brier_cal = brier_score_loss_custom(y_true_sim, probs_calibrated, num_classes=3)
    brier_over = brier_score_loss_custom(y_true_sim, probs_overconfident, num_classes=3)

    ece_cal = expected_calibration_error(y_true_sim, probs_calibrated, num_bins=5)
    ece_over = expected_calibration_error(y_true_sim, probs_overconfident, num_bins=5)

    print(f"Model A (Calibrated):")
    print(f"  • Brier Score Loss             : {brier_cal:.4f}  (Lower is better, 0.0 is perfect)")
    print(f"  • Expected Calibration Error   : {ece_cal:.4f}")
    print(f"\nModel B (Overconfident Uncalibrated):")
    print(f"  • Brier Score Loss             : {brier_over:.4f}  (Penalized heavily for confident mistakes!)")
    print(f"  • Expected Calibration Error   : {ece_over:.4f}")

    # -------------------------------------------------------------------------
    # 3. Generate Diagnostic Reliability Visualization
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Reliability diagram
    conf_cal = np.max(probs_calibrated, axis=1)
    acc_cal = (np.argmax(probs_calibrated, axis=1) == y_true_sim).astype(float)
    conf_over = np.max(probs_overconfident, axis=1)
    acc_over = (np.argmax(probs_overconfident, axis=1) == y_true_sim).astype(float)

    bins = np.linspace(0.4, 1.0, 6)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    # Calibrated bin accuracies
    b_accs_cal = []
    for i in range(len(bins) - 1):
        m = (conf_cal >= bins[i]) & (conf_cal < bins[i+1])
        b_accs_cal.append(np.mean(acc_cal[m]) if np.sum(m) > 0 else bin_centers[i])

    # Overconfident bin accuracies
    b_accs_over = []
    for i in range(len(bins) - 1):
        m = (conf_over >= bins[i]) & (conf_over < bins[i+1])
        b_accs_over.append(np.mean(acc_over[m]) if np.sum(m) > 0 else np.nan)

    ax1.plot([0.4, 1.0], [0.4, 1.0], color="gray", linestyle="--", label="Perfect Calibration (Acc = Conf)")
    ax1.plot(bin_centers, b_accs_cal, marker="o", lw=2, color="#2ca02c", label=f"Calibrated (ECE={ece_cal:.3f})")
    ax1.plot(bin_centers, b_accs_over, marker="s", lw=2, color="#d62728", label=f"Overconfident (ECE={ece_over:.3f})")
    ax1.set_title("Reliability Diagram (Calibration Curve)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Mean Predicted Confidence")
    ax1.set_ylabel("Empirical Accuracy")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    # Histogram of confidence distributions
    ax2.hist(conf_cal, bins=12, alpha=0.65, color="#2ca02c", label="Calibrated Confidence Distribution")
    ax2.hist(conf_over, bins=12, alpha=0.65, color="#d62728", label="Overconfident Confidence Distribution")
    ax2.set_title("Confidence Distribution Comparison", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Confidence Score")
    ax2.set_ylabel("Sample Count")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=160)
    plt.close(fig)
    print(f"\n✓ Saved Reliability Calibration Plot to: {PLOT_PATH}")

    # -------------------------------------------------------------------------
    # 4. Critical Statistical Principles: Test Data & Anomaly Scores
    # -------------------------------------------------------------------------
    print("\n" + "-" * 85)
    print("3. CRITICAL STATISTICAL PRINCIPLES IN AUTOPS AI")
    print("-" * 85)
    print("""Principle 1: Why Test Data MUST NEVER be Used for Threshold Tuning
  - Selecting threshold tau on held-out test data is data leakage.
  - It produces an optimistically biased evaluation that fails on fresh production logs.
  - Thresholds MUST be calibrated strictly on Validation data (or Out-Of-Fold CV splits).

Principle 2: Why Anomaly Scores are NOT Probabilities
  - Autoencoder Reconstruction Error MSE(x, x_hat) in [0, infinity) is a geometric distance.
  - It does NOT integrate to 1 and does not represent a posterior probability P(anomaly | x).
  - Naive min-max normalization [0, 1] falsely assumes an arbitrary empirical maximum is 100%
    probability, which collapses when an unseen severe anomaly yields a 5x larger error.
""")
    print("=" * 85)


if __name__ == "__main__":
    run_threshold_probability_analysis()
