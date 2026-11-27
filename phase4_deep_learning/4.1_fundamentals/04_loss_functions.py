"""04_loss_functions.py - Quantifying Prediction Error in Neural Networks.

AutoOps AI – Phase 4.1: Deep Learning Fundamentals

This script demonstrates:
1. The mathematical definitions and purposes of three foundational loss functions:
   - Mean Squared Error (MSE) - Regression
   - Binary Cross-Entropy (BCE) - Binary Classification
   - Categorical Cross-Entropy (CCE) - Multi-Class Classification
2. Practical AutoOps use cases for each loss function.
3. Why Cross-Entropy severely penalizes confident mistakes (logarithmic scaling).
4. Numerical stability considerations (clipping probabilities to avoid log(0)).
"""

import numpy as np

print("=" * 70)
print("AUTOOPS AI – PHASE 4.1: DEEP LEARNING FUNDAMENTALS")
print("MODULE 04: LOSS FUNCTIONS")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Mean Squared Error (MSE) - Regression Tasks
# ---------------------------------------------------------------------------
print("\n--- 1. MEAN SQUARED ERROR (MSE) ---")
print("""Mathematical Formula:
  MSE = (1 / N) * Σ (y_i - y_hat_i)^2

When to use in AutoOps:
  Regression problems, such as predicting continuous numerical metrics:
  - Database query execution duration (e.g., predicting 4200ms vs. actual 4150ms).
  - CPU temperature or RAM consumption percentage in future minutes.
""")

def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculates Mean Squared Error between true and predicted continuous values."""
    return float(np.mean((y_true - y_pred) ** 2))

# Example: Predicting database query latency (in seconds) for 4 queries
actual_latency = np.array([1.2, 4.5, 0.3, 2.8])     # Ground truth latency
predicted_good = np.array([1.1, 4.3, 0.4, 2.9])     # Accurate model predictions
predicted_poor = np.array([2.5, 1.2, 1.5, 0.5])     # Inaccurate model predictions

mse_good = mean_squared_error(actual_latency, predicted_good)
mse_poor = mean_squared_error(actual_latency, predicted_poor)

print(f"Actual latencies   : {actual_latency} sec")
print(f"Good model predicts: {predicted_good} sec -> MSE Loss: {mse_good:.4f}")
print(f"Poor model predicts: {predicted_poor} sec -> MSE Loss: {mse_poor:.4f}")

# ---------------------------------------------------------------------------
# 2. Binary Cross-Entropy (BCE) - Binary Classification Tasks
# ---------------------------------------------------------------------------
print("\n--- 2. BINARY CROSS-ENTROPY (BCE) / LOG LOSS ---")
print("""Mathematical Formula:
  BCE = - (1 / N) * Σ [ y * ln(y_hat) + (1 - y) * ln(1 - y_hat) ]

When to use in AutoOps:
  Two-class decision problems:
  - Is this log message an anomaly? (1 = Outage / Anomaly, 0 = Normal Operation)
  - Will this service crash within 10 minutes? (1 = Yes, 0 = No)
""")

def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> float:
    """
    Calculates Binary Cross-Entropy.
    Clips y_pred to [eps, 1 - eps] to avoid mathematically undefined ln(0).
    """
    y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
    loss = -np.mean(y_true * np.log(y_pred_clipped) + (1.0 - y_true) * np.log(1.0 - y_pred_clipped))
    return float(loss)

# Example: 4 log lines labeled for anomaly detection (1 = Anomaly, 0 = Normal)
y_true_binary = np.array([1, 1, 0, 0])

# Model A: High confidence correct predictions
y_pred_confident_correct = np.array([0.96, 0.91, 0.04, 0.08])

# Model B: Low confidence / hesitant predictions
y_pred_hesitant = np.array([0.55, 0.52, 0.48, 0.45])

# Model C: Confident incorrect predictions (Catastrophic failure mode)
y_pred_confident_wrong = np.array([0.05, 0.10, 0.90, 0.95])

bce_a = binary_cross_entropy(y_true_binary, y_pred_confident_correct)
bce_b = binary_cross_entropy(y_true_binary, y_pred_hesitant)
bce_c = binary_cross_entropy(y_true_binary, y_pred_confident_wrong)

print(f"Ground Truth labels: {y_true_binary}")
print(f"Model A (Confident & Correct): {y_pred_confident_correct} -> BCE Loss: {bce_a:.4f}")
print(f"Model B (Uncertain/Hesitant) : {y_pred_hesitant} -> BCE Loss: {bce_b:.4f}")
print(f"Model C (Confident & WRONG)  : {y_pred_confident_wrong} -> BCE Loss: {bce_c:.4f}")

# ---------------------------------------------------------------------------
# 3. Categorical Cross-Entropy (CCE) - Multi-Class Classification Tasks
# ---------------------------------------------------------------------------
print("\n--- 3. CATEGORICAL CROSS-ENTROPY (CCE) ---")
print("""Mathematical Formula (for One-Hot Encoded Targets):
  CCE = - (1 / N) * Σ_i Σ_c [ y_{i,c} * ln(y_hat_{i,c}) ]

When to use in AutoOps:
  Multi-class categorization where classes are mutually exclusive:
  - Classifying log messages into [INFO, WARNING, ERROR].
""")

def categorical_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> float:
    """
    Calculates Categorical Cross-Entropy for one-hot encoded targets.
    Clips predictions to [eps, 1.0] to prevent ln(0).
    """
    y_pred_clipped = np.clip(y_pred, eps, 1.0)
    # Sum over classes (axis=-1), then average over batch
    loss = -np.mean(np.sum(y_true * np.log(y_pred_clipped), axis=-1))
    return float(loss)

# Target: 3 log samples one-hot encoded:
# Row 0: ERROR   -> [0, 0, 1]
# Row 1: WARNING -> [0, 1, 0]
# Row 2: INFO    -> [1, 0, 0]
y_true_cce = np.array([
    [0, 0, 1],  # Ground truth: ERROR
    [0, 1, 0],  # Ground truth: WARNING
    [1, 0, 0]   # Ground truth: INFO
])

# Prediction Scenario 1: Excellent predictions matching ground truth
y_pred_cce_good = np.array([
    [0.02, 0.05, 0.93],  # 93% confident ERROR
    [0.05, 0.88, 0.07],  # 88% confident WARNING
    [0.91, 0.06, 0.03]   # 91% confident INFO
])

# Prediction Scenario 2: Severe misclassification (predicts INFO on a true ERROR outage!)
y_pred_cce_bad = np.array([
    [0.92, 0.06, 0.02],  # Missed error! 92% confident it's INFO!
    [0.45, 0.40, 0.15],  # Confused warning
    [0.10, 0.20, 0.70]   # False error on info
])

cce_loss_good = categorical_cross_entropy(y_true_cce, y_pred_cce_good)
cce_loss_bad = categorical_cross_entropy(y_true_cce, y_pred_cce_bad)

print(f"Good Classifier Predictions -> CCE Loss: {cce_loss_good:.4f}")
print(f"Poor Classifier Predictions -> CCE Loss: {cce_loss_bad:.4f}")

# ---------------------------------------------------------------------------
# 4. The Logarithmic Penalty Demonstration
# ---------------------------------------------------------------------------
print("\n--- 4. WHY CROSS-ENTROPY PENALIZES CONFIDENT ERRORS ---")
print("Loss value for true label = 1 as predicted probability varies:")
test_probs = [0.99, 0.90, 0.75, 0.50, 0.25, 0.10, 0.01, 0.001]
for p in test_probs:
    penalty = -np.log(p)
    bar = "=" * min(int(penalty * 4), 40)
    print(f"  Predicted P(true_class) = {p:5.3f} -> Loss = {penalty:7.4f} | {bar}")

print("""\nNotice the asymptotic curve:
As confidence in the CORRECT class drops towards 0, the loss explodes towards infinity!
This property forces the neural network optimizer to prioritize fixing catastrophic errors.""")

print("\n" + "=" * 70)
print("MODULE 04 COMPLETE: Loss functions and error metrics verified.")
print("=" * 70)
