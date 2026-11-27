"""metrics_calculator.py - Reusable Classification and Ranking Metrics Engine.

AutoOps AI – Model Evaluation and Optimization

This module provides a pure, vectorized metric calculation engine implemented
with mathematically rigorous formulas, handling edge cases (such as zero division)
gracefully.

Functions provided:
1. confusion_matrix_custom(y_true, y_pred, labels=None)
2. accuracy_custom(y_true, y_pred)
3. precision_recall_f1_support(y_true, y_pred, labels=None, average=None, zero_division=0.0)
4. specificity_custom(y_true, y_pred, labels=None, average="macro", zero_division=0.0)
5. roc_curve_binary(y_true, y_score)
6. roc_auc_score_binary(y_true, y_score)
7. roc_auc_score_multiclass(y_true, y_prob, labels=None, average="macro")
8. precision_recall_curve_binary(y_true, y_score)
9. average_precision_score_binary(y_true, y_score)
10. brier_score_loss_custom(y_true, y_prob, num_classes=None)
11. expected_calibration_error(y_true, y_prob, num_bins=5)
"""

from typing import List, Tuple, Dict, Any, Optional, Union
import numpy as np


def confusion_matrix_custom(
    y_true: Union[List[Any], np.ndarray],
    y_pred: Union[List[Any], np.ndarray],
    labels: Optional[List[Any]] = None
) -> np.ndarray:
    """
    Computes a multiclass confusion matrix C where:
      C[i, j] is the count of samples with true class i predicted as class j.
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_t, y_p]))
    else:
        labels = np.asarray(labels)

    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k), dtype=np.int64)

    for yt, yp in zip(y_t, y_p):
        if yt in label_to_idx and yp in label_to_idx:
            cm[label_to_idx[yt], label_to_idx[yp]] += 1

    return cm


def accuracy_custom(
    y_true: Union[List[Any], np.ndarray],
    y_pred: Union[List[Any], np.ndarray]
) -> float:
    """
    Computes overall classification accuracy:
      Accuracy = sum(y_true == y_pred) / N
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if len(y_t) == 0:
        return 0.0
    return float(np.mean(y_t == y_p))


def precision_recall_f1_support(
    y_true: Union[List[Any], np.ndarray],
    y_pred: Union[List[Any], np.ndarray],
    labels: Optional[List[Any]] = None,
    average: Optional[str] = "weighted",
    zero_division: float = 0.0
) -> Dict[str, Any]:
    """
    Computes Precision, Recall, Specificity, F1-Score, and Support per class
    along with micro, macro, and weighted aggregations.

    Formulas:
      Precision = TP / (TP + FP)
      Recall = TP / (TP + FN)
      F1-Score = 2 * Precision * Recall / (Precision + Recall)
      Support = Number of ground truth instances of that class
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_t, y_p]))
    else:
        labels = np.asarray(labels)

    k = len(labels)
    cm = confusion_matrix_custom(y_t, y_p, labels=labels)

    tp = np.diag(cm).astype(np.float64)
    fp = np.sum(cm, axis=0) - tp
    fn = np.sum(cm, axis=1) - tp
    tn = np.sum(cm) - (tp + fp + fn)
    support = np.sum(cm, axis=1).astype(np.int64)

    # Per-class calculations
    precision_per_class = np.zeros(k, dtype=np.float64)
    recall_per_class = np.zeros(k, dtype=np.float64)
    specificity_per_class = np.zeros(k, dtype=np.float64)
    f1_per_class = np.zeros(k, dtype=np.float64)

    for i in range(k):
        # Precision
        denom_p = tp[i] + fp[i]
        precision_per_class[i] = tp[i] / denom_p if denom_p > 0 else zero_division

        # Recall
        denom_r = tp[i] + fn[i]
        recall_per_class[i] = tp[i] / denom_r if denom_r > 0 else zero_division

        # Specificity
        denom_s = tn[i] + fp[i]
        specificity_per_class[i] = tn[i] / denom_s if denom_s > 0 else zero_division

        # F1
        denom_f = precision_per_class[i] + recall_per_class[i]
        if denom_f > 0:
            f1_per_class[i] = 2.0 * (precision_per_class[i] * recall_per_class[i]) / denom_f
        else:
            f1_per_class[i] = zero_division

    total_samples = np.sum(support)

    # Micro aggregation (pooled global TP, FP, FN)
    micro_tp = np.sum(tp)
    micro_fp = np.sum(fp)
    micro_fn = np.sum(fn)
    micro_tn = np.sum(tn)

    micro_prec = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) > 0 else zero_division
    micro_rec = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) > 0 else zero_division
    micro_spec = micro_tn / (micro_tn + micro_fp) if (micro_tn + micro_fp) > 0 else zero_division
    micro_f1 = (2.0 * micro_prec * micro_rec / (micro_prec + micro_rec)) if (micro_prec + micro_rec) > 0 else zero_division

    # Macro aggregation (unweighted mean)
    macro_prec = float(np.mean(precision_per_class)) if k > 0 else zero_division
    macro_rec = float(np.mean(recall_per_class)) if k > 0 else zero_division
    macro_spec = float(np.mean(specificity_per_class)) if k > 0 else zero_division
    macro_f1 = float(np.mean(f1_per_class)) if k > 0 else zero_division

    # Weighted aggregation (class-support weighted mean)
    if total_samples > 0:
        weights = support.astype(np.float64) / total_samples
        weighted_prec = float(np.sum(precision_per_class * weights))
        weighted_rec = float(np.sum(recall_per_class * weights))
        weighted_spec = float(np.sum(specificity_per_class * weights))
        weighted_f1 = float(np.sum(f1_per_class * weights))
    else:
        weighted_prec = macro_prec
        weighted_rec = macro_rec
        weighted_spec = macro_spec
        weighted_f1 = macro_f1

    result = {
        "labels": [str(l) for l in labels],
        "confusion_matrix": cm.tolist(),
        "per_class": {
            str(labels[i]): {
                "precision": float(precision_per_class[i]),
                "recall": float(recall_per_class[i]),
                "specificity": float(specificity_per_class[i]),
                "f1_score": float(f1_per_class[i]),
                "support": int(support[i]),
                "tp": int(tp[i]),
                "fp": int(fp[i]),
                "fn": int(fn[i]),
                "tn": int(tn[i])
            }
            for i in range(k)
        },
        "micro": {
            "precision": float(micro_prec),
            "recall": float(micro_rec),
            "specificity": float(micro_spec),
            "f1_score": float(micro_f1)
        },
        "macro": {
            "precision": float(macro_prec),
            "recall": float(macro_rec),
            "specificity": float(macro_spec),
            "f1_score": float(macro_f1)
        },
        "weighted": {
            "precision": float(weighted_prec),
            "recall": float(weighted_rec),
            "specificity": float(weighted_spec),
            "f1_score": float(weighted_f1)
        }
    }

    if average is not None:
        result["selected_average"] = average
        result["precision"] = result[average]["precision"]
        result["recall"] = result[average]["recall"]
        result["specificity"] = result[average]["specificity"]
        result["f1_score"] = result[average]["f1_score"]

    return result


def specificity_custom(
    y_true: Union[List[Any], np.ndarray],
    y_pred: Union[List[Any], np.ndarray],
    labels: Optional[List[Any]] = None,
    average: str = "macro",
    zero_division: float = 0.0
) -> float:
    """Computes specificity (True Negative Rate) for multiclass or binary."""
    res = precision_recall_f1_support(y_true, y_pred, labels=labels, average=average, zero_division=zero_division)
    return float(res[average]["specificity"])


def roc_curve_binary(
    y_true: Union[List[int], np.ndarray],
    y_score: Union[List[float], np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Receiver Operating Characteristic (ROC) curve for binary targets (0 or 1).
    Returns (fpr, tpr, thresholds).
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)

    # Sort descending by score
    desc_idx = np.argsort(-y_s)
    y_t_sorted = y_t[desc_idx]
    y_s_sorted = y_s[desc_idx]

    distinct_indices = np.where(np.diff(y_s_sorted))[0]
    threshold_idxs = np.concatenate([distinct_indices, [len(y_s_sorted) - 1]])

    tps = np.cumsum(y_t_sorted == 1)[threshold_idxs]
    fps = np.cumsum(y_t_sorted == 0)[threshold_idxs]
    thresholds = y_s_sorted[threshold_idxs]

    total_p = np.sum(y_t == 1)
    total_n = np.sum(y_t == 0)

    tpr = tps / total_p if total_p > 0 else np.zeros_like(tps, dtype=np.float64)
    fpr = fps / total_n if total_n > 0 else np.zeros_like(fps, dtype=np.float64)

    # Add (0, 0) point at threshold max + 1
    tpr = np.concatenate([[0.0], tpr])
    fpr = np.concatenate([[0.0], fpr])
    thresholds = np.concatenate([[thresholds[0] + 1.0 if len(thresholds) > 0 else 1.0], thresholds])

    return fpr, tpr, thresholds


def _trapezoid_area(y: np.ndarray, x: np.ndarray) -> float:
    """Computes numerical integral using trapezoidal rule without NumPy version dependency."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return 0.0
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


def roc_auc_score_binary(
    y_true: Union[List[int], np.ndarray],
    y_score: Union[List[float], np.ndarray]
) -> float:
    """Computes Area Under the ROC Curve (ROC-AUC) via the trapezoidal rule."""
    fpr, tpr, _ = roc_curve_binary(y_true, y_score)
    return _trapezoid_area(tpr, fpr)


def roc_auc_score_multiclass(
    y_true: Union[List[Any], np.ndarray],
    y_prob: np.ndarray,
    labels: Optional[List[Any]] = None,
    average: str = "macro"
) -> float:
    """
    Computes One-vs-Rest (OvR) multiclass ROC-AUC.
    """
    y_t = np.asarray(y_true)
    if labels is None:
        labels = np.unique(y_t)
    else:
        labels = np.asarray(labels)

    k = len(labels)
    label_to_idx = {label: i for i, label in enumerate(labels)}
    aucs = []
    supports = []

    for i, label in enumerate(labels):
        binary_true = (y_t == label).astype(np.int64)
        if len(np.unique(binary_true)) < 2:
            continue
        scores = y_prob[:, i]
        auc_i = roc_auc_score_binary(binary_true, scores)
        aucs.append(auc_i)
        supports.append(np.sum(binary_true))

    if not aucs:
        return 0.5

    if average == "macro":
        return float(np.mean(aucs))
    elif average == "weighted":
        total = np.sum(supports)
        weights = np.array(supports) / total if total > 0 else np.ones(len(supports)) / len(supports)
        return float(np.sum(np.array(aucs) * weights))
    else:
        return float(np.mean(aucs))


def precision_recall_curve_binary(
    y_true: Union[List[int], np.ndarray],
    y_score: Union[List[float], np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Precision-Recall curve for binary targets.
    Returns (precision, recall, thresholds).
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)

    desc_idx = np.argsort(-y_s)
    y_t_sorted = y_t[desc_idx]
    y_s_sorted = y_s[desc_idx]

    distinct_indices = np.where(np.diff(y_s_sorted))[0]
    threshold_idxs = np.concatenate([distinct_indices, [len(y_s_sorted) - 1]])

    tps = np.cumsum(y_t_sorted == 1)[threshold_idxs]
    fps = np.cumsum(y_t_sorted == 0)[threshold_idxs]
    thresholds = y_s_sorted[threshold_idxs]

    total_p = np.sum(y_t == 1)

    precision = tps / (tps + fps)
    recall = tps / total_p if total_p > 0 else np.zeros_like(tps, dtype=np.float64)

    # PR curve conventions: ends at recall=0, precision=1
    precision = np.concatenate([[1.0], precision])
    recall = np.concatenate([[0.0], recall])

    return precision, recall, thresholds


def average_precision_score_binary(
    y_true: Union[List[int], np.ndarray],
    y_score: Union[List[float], np.ndarray]
) -> float:
    """
    Computes Average Precision (AP), which summarizes the Precision-Recall curve:
      AP = sum_n (R_n - R_{n-1}) * P_n
    """
    precision, recall, _ = precision_recall_curve_binary(y_true, y_score)
    # Sort by recall
    sort_idx = np.argsort(recall)
    rec_sorted = recall[sort_idx]
    prec_sorted = precision[sort_idx]

    # Calculate trapezoidal area
    return _trapezoid_area(prec_sorted, rec_sorted)


def brier_score_loss_custom(
    y_true: Union[List[Any], np.ndarray],
    y_prob: np.ndarray,
    num_classes: Optional[int] = None
) -> float:
    """
    Computes the multiclass Brier score (mean squared error of probability predictions):
      Brier = (1/N) * sum_{i=1}^N sum_{k=1}^K (y_{ik} - p_{ik})^2
    Ranges from 0.0 (perfectly calibrated, confident) to 2.0 (maximum penalty).
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_prob, dtype=np.float64)
    n = len(y_t)
    if n == 0:
        return 0.0

    k = y_p.shape[1] if y_p.ndim > 1 else 2
    if num_classes is not None:
        k = num_classes

    # One-hot encode y_true if integer indices
    if y_p.ndim > 1:
        one_hot = np.zeros_like(y_p)
        for i, val in enumerate(y_t):
            one_hot[i, int(val)] = 1.0
        return float(np.mean(np.sum((y_p - one_hot) ** 2, axis=1)))
    else:
        # Binary case
        return float(np.mean((y_p - y_t) ** 2))


def expected_calibration_error(
    y_true: Union[List[int], np.ndarray],
    y_prob: np.ndarray,
    num_bins: int = 5
) -> float:
    """
    Computes Expected Calibration Error (ECE) across confidence bins:
      ECE = sum_{b=1}^B (|B_b| / N) * |acc(B_b) - conf(B_b)|
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)

    confidences = np.max(y_p, axis=1) if y_p.ndim > 1 else y_p
    predictions = np.argmax(y_p, axis=1) if y_p.ndim > 1 else (y_p >= 0.5).astype(np.int64)

    accuracies = (predictions == y_t)
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    total_samples = len(y_t)

    for i in range(num_bins):
        bin_mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        bin_size = np.sum(bin_mask)
        if bin_size > 0:
            bin_acc = np.mean(accuracies[bin_mask])
            bin_conf = np.mean(confidences[bin_mask])
            ece += (bin_size / total_samples) * abs(bin_acc - bin_conf)

    return float(ece)
