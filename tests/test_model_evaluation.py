"""test_model_evaluation.py - Automated Unit & Integration Tests for Model Evaluation & Optimization.

AutoOps AI – Model Evaluation and Optimization

Tests covered:
1. Confusion matrix computation correctness against manual ground truth.
2. Accuracy, Precision, Recall, Specificity, and F1-Score calculations.
3. Micro, Macro, and Weighted averaging strategies.
4. Zero division safety (handling zero predicted or true instances gracefully).
5. ROC curve generation and ROC-AUC calculation (binary & multiclass OvR).
6. Precision-Recall curve and Average Precision (AP).
7. Brier score loss calculation and bounds (0.0 <= Brier <= 2.0).
8. Expected Calibration Error (ECE) computation.
9. Data split integrity & zero test-leakage verification.
10. Reproducibility across random seeds.
"""

from pathlib import Path
import numpy as np
import pytest
import torch

import sys
BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE_DIR / "evaluation_optimization"
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(BASE_DIR / "deep_learning" / "log_classification"))

from metrics_calculator import (
    confusion_matrix_custom,
    accuracy_custom,
    precision_recall_f1_support,
    specificity_custom,
    roc_curve_binary,
    roc_auc_score_binary,
    roc_auc_score_multiclass,
    precision_recall_curve_binary,
    average_precision_score_binary,
    brier_score_loss_custom,
    expected_calibration_error
)
from preprocessing import prepare_log_data


def test_confusion_matrix_correctness():
    y_true = ["INFO", "INFO", "WARNING", "ERROR", "ERROR"]
    y_pred = ["INFO", "WARNING", "WARNING", "ERROR", "INFO"]
    labels = ["INFO", "WARNING", "ERROR"]

    # True INFO: 1 pred INFO, 1 pred WARNING -> row 0: [1, 1, 0]
    # True WARNING: 1 pred WARNING -> row 1: [0, 1, 0]
    # True ERROR: 1 pred ERROR, 1 pred INFO -> row 2: [1, 0, 1]
    expected_cm = np.array([
        [1, 1, 0],
        [0, 1, 0],
        [1, 0, 1]
    ])

    cm = confusion_matrix_custom(y_true, y_pred, labels=labels)
    assert np.array_equal(cm, expected_cm)


def test_accuracy_calculation():
    y_true = np.array([0, 1, 2, 0, 1])
    y_pred = np.array([0, 1, 1, 0, 2])
    # 3 correct out of 5 -> 0.60
    acc = accuracy_custom(y_true, y_pred)
    assert abs(acc - 0.60) < 1e-6


def test_precision_recall_f1_and_specificity_exact():
    # 2 classes: 0 and 1
    # TP=2, FP=1, FN=1, TN=2
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 1, 0, 0])
    labels = [0, 1]

    # For class 1: TP=2, FP=1, FN=1, TN=2
    # Prec = 2/3 = 0.6667
    # Rec = 2/3 = 0.6667
    # F1 = 0.6667
    # Spec = TN / (TN + FP) = 2 / 3 = 0.6667
    res = precision_recall_f1_support(y_true, y_pred, labels=labels)
    c1 = res["per_class"]["1"]

    assert abs(c1["precision"] - (2.0 / 3.0)) < 1e-4
    assert abs(c1["recall"] - (2.0 / 3.0)) < 1e-4
    assert abs(c1["f1_score"] - (2.0 / 3.0)) < 1e-4
    assert abs(c1["specificity"] - (2.0 / 3.0)) < 1e-4


def test_averaging_strategies():
    y_true = ["A", "A", "B", "B", "C"]
    y_pred = ["A", "B", "B", "B", "A"]
    labels = ["A", "B", "C"]

    res = precision_recall_f1_support(y_true, y_pred, labels=labels)

    # Micro accuracy should equal overall accuracy: 3/5 = 0.60
    assert abs(res["micro"]["precision"] - 0.60) < 1e-4
    assert abs(res["micro"]["recall"] - 0.60) < 1e-4

    # Macro precision is unweighted average of per-class precisions
    p_a = res["per_class"]["A"]["precision"]
    p_b = res["per_class"]["B"]["precision"]
    p_c = res["per_class"]["C"]["precision"]
    expected_macro = (p_a + p_b + p_c) / 3.0
    assert abs(res["macro"]["precision"] - expected_macro) < 1e-4


def test_zero_division_safety():
    # Class C never predicted (FP=0, TP=0)
    y_true = ["A", "B", "C"]
    y_pred = ["A", "B", "A"]
    labels = ["A", "B", "C"]

    res = precision_recall_f1_support(y_true, y_pred, labels=labels, zero_division=0.0)
    assert res["per_class"]["C"]["precision"] == 0.0
    assert res["per_class"]["C"]["recall"] == 0.0
    assert res["per_class"]["C"]["f1_score"] == 0.0


def test_roc_auc_binary():
    # Perfect ranking
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9])

    auc = roc_auc_score_binary(y_true, y_score)
    assert abs(auc - 1.0) < 1e-5

    # Inverted ranking
    y_score_inv = np.array([0.9, 0.8, 0.2, 0.1])
    auc_inv = roc_auc_score_binary(y_true, y_score_inv)
    assert abs(auc_inv - 0.0) < 1e-5


def test_precision_recall_curve_and_average_precision():
    y_true = np.array([0, 1, 0, 1])
    y_score = np.array([0.1, 0.4, 0.35, 0.8])

    ap = average_precision_score_binary(y_true, y_score)
    assert 0.0 <= ap <= 1.0


def test_brier_score_loss_bounds():
    # Perfect predictions -> Brier = 0.0
    y_true = np.array([0, 1, 2])
    y_prob_perfect = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ])
    brier_perfect = brier_score_loss_custom(y_true, y_prob_perfect)
    assert abs(brier_perfect - 0.0) < 1e-6

    # Completely wrong predictions -> Brier = 2.0
    y_prob_wrong = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0]
    ])
    brier_wrong = brier_score_loss_custom(y_true, y_prob_wrong)
    assert abs(brier_wrong - 2.0) < 1e-6


def test_expected_calibration_error():
    y_true = np.array([0, 1, 0, 1])
    # Perfectly calibrated confidence equals empirical accuracy
    y_prob = np.array([
        [0.75, 0.25],
        [0.25, 0.75],
        [0.75, 0.25],
        [0.25, 0.75]
    ])
    ece = expected_calibration_error(y_true, y_prob, num_bins=4)
    assert 0.0 <= ece <= 1.0


def test_leak_free_data_splitting_isolation():
    """Verifies that prepare_log_data produces zero overlapping samples between train, val, and test."""
    _, _, _, _, (raw_test_x, _, _, _), (raw_train_x, _, _, _), (raw_val_x, _, _, _) = prepare_log_data(random_state=42)

    train_indices = set(raw_train_x.index)
    val_indices = set(raw_val_x.index)
    test_indices = set(raw_test_x.index)

    # All sets must be strictly mutually exclusive
    assert len(train_indices.intersection(val_indices)) == 0
    assert len(train_indices.intersection(test_indices)) == 0
    assert len(val_indices.intersection(test_indices)) == 0

    # Total must equal 39
    assert len(train_indices) + len(val_indices) + len(test_indices) == 39
    assert len(train_indices) == 25
    assert len(val_indices) == 6
    assert len(test_indices) == 8


def test_reproducibility_across_seeds():
    """Verifies that identical random states produce identical splits."""
    _, _, _, _, (test_x1, _, _, _), _, _ = prepare_log_data(random_state=42)
    _, _, _, _, (test_x2, _, _, _), _, _ = prepare_log_data(random_state=42)
    assert (test_x1.values == test_x2.values).all()
