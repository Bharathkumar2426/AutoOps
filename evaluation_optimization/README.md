# AutoOps AI – Model Evaluation and Optimization

## 1. Overview & Pedagogical Scope

The **Model Evaluation and Optimization** module provides an end-to-end framework for evaluating, comparing, diagnosing, and optimizing Machine Learning and Deep Learning models within the AutoOps AI software engineering assistant platform.

### Core Objectives
1. **Rigor & Fairness:** Establishing strict evaluation boundaries with zero data leakage, fair baselines, and clear task separation between classification and anomaly detection.
2. **Comprehensive Metric Formulation:** Vectorized, edge-case-safe implementations of precision, recall, specificity, F1-scores, ROC-AUC, PR-AUC, Brier score, and expected calibration error.
3. **Deep Learning Diagnostics:** Monitoring loss/accuracy trajectories, detecting underfitting vs. overfitting, tracking gradient norms, and understanding learning rate dynamics.
4. **Controlled Optimization:** Practical demonstrations of hyperparameter tuning, batch size effects, optimizer comparisons (SGD, Adam, AdamW), and regularization.
5. **Probability & Decision Analysis:** Analyzing operational decision thresholds, probability calibration, and understanding why anomaly scores are geometric distance metrics rather than probabilities.

---

## 2. Directory Structure

```text
evaluation_optimization/
├── README.md                           # Comprehensive technical documentation & experimental results
├── metrics_calculator.py               # Reusable pure vectorized metric calculation engine
├── evaluation_fundamentals.py          # Part 1: Splits, Generalization, Bias-Variance, Leakage, Seed Control
├── classification_metrics.py           # Part 2: Multiclass metrics, Averaging schemes, ROC/PR, Imbalance paradox
├── training_diagnostics.py             # Part 3: Learning curves, Over/Underfitting diagnosis, Early Stopping, Gradients
├── model_comparator.py                 # Part 4: Fair multi-model benchmark (NB vs. MLP vs. LSTM + Autoencoder)
├── optimization_experiments.py         # Part 5: Controlled experiments (LR, Batch Size, Optimizers, Regularization, Grid/Random)
├── threshold_probability_analysis.py   # Part 6: Operational thresholds, Calibration, Brier score, Anomaly vs. Probability
└── outputs/
    ├── bias_variance_demo.png          # Visual demonstration of Underfitting vs. Balanced vs. Overfitting
    ├── roc_pr_curves.png               # Multiclass One-vs-Rest ROC & Precision-Recall curves
    ├── training_diagnostics.png        # 4-panel training diagnostic plot (Loss, Accuracy, LR sweep, Gradient norm)
    ├── optimization_experiments.png    # Optimizer convergence & batch size dynamics comparison plot
    ├── calibration_reliability.png     # Reliability diagram (calibration curves) & confidence histogram
    ├── classification_metrics.json     # Detailed classification metrics across averaging schemes
    ├── model_comparison_report.json    # Complete multi-model benchmark results across all 4 models
    └── optimization_summary.json       # Hyperparameter search results (Grid vs. Random search)
```

---

## 3. Mathematical Foundations & Metric Definitions

### Classification Metrics
Let $K$ be the number of classes. For each class $k$:
- **True Positives ($\text{TP}_k$):** Samples correctly predicted as class $k$.
- **False Positives ($\text{FP}_k$):** Samples incorrectly predicted as class $k$.
- **False Negatives ($\text{FN}_k$):** Samples of class $k$ incorrectly predicted as another class.
- **True Negatives ($\text{TN}_k$):** Samples of other classes correctly predicted as not class $k$.

$$\text{Accuracy} = \frac{\sum_{k=1}^K \text{TP}_k}{N}$$

$$\text{Precision}_k = \frac{\text{TP}_k}{\text{TP}_k + \text{FP}_k}, \quad \text{Recall}_k = \frac{\text{TP}_k}{\text{TP}_k + \text{FN}_k}, \quad \text{Specificity}_k = \frac{\text{TN}_k}{\text{TN}_k + \text{FP}_k}$$

$$\text{F1-Score}_k = 2 \cdot \frac{\text{Precision}_k \cdot \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}$$

### Multiclass Averaging Schemes
- **Micro Averaging:** Aggregates global counts $\sum \text{TP}_k, \sum \text{FP}_k, \sum \text{FN}_k$. Micro F1 equals overall multiclass accuracy.
- **Macro Averaging:** Unweighted arithmetic mean $\frac{1}{K}\sum_{k=1}^K M_k$. Gives equal weight to rare classes, highlighting minority class failures.
- **Weighted Averaging:** Support-weighted mean $\sum_{k=1}^K \frac{N_k}{N} M_k$, reflecting true sample proportions.

### Probability Calibration & Ranking Metrics
- **Brier Score Loss:** Measures mean squared error between predicted probabilities and one-hot true indicators ($0 \le \text{BS} \le 2$):
  $$\text{BS} = \frac{1}{N}\sum_{i=1}^N \sum_{k=1}^K (p_{ik} - y_{ik})^2$$
- **Expected Calibration Error (ECE):**
  $$\text{ECE} = \sum_{b=1}^B \frac{|B_b|}{N} \cdot |\text{acc}(B_b) - \text{conf}(B_b)|$$
- **Area Under the ROC Curve (ROC-AUC):** Integral of True Positive Rate against False Positive Rate across all thresholds.
- **Average Precision (PR-AUC):** Area under the Precision-Recall curve, sensitive to rare classes in imbalanced settings.

---

## 4. Empirical Benchmark Results across Models

All classification models were trained on the identical **25 training samples** and evaluated blindly on the **8 held-out test samples** (`ml/log_dataset.csv`). The Autoencoder was evaluated separately on its designated 26-sample anomaly test set.

### Classification Models Benchmark
| Model | Algorithm / Representation | Test Accuracy | Weighted F1 | Macro F1 | Latency (ms) | Parameters | Model Size |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Multinomial Naive Bayes** | Classical ML (TF-IDF 59 terms) | **50.00%** | **0.3929** | **0.4127** | 0.518 ms | 489 | In-memory |
| **PyTorch MLP Classifier** | Dense DL (59 $\to$ 16 $\to$ 3) | 37.50% | 0.3333 | 0.3333 | **0.357 ms** | 2,771 | 14.0 KB |
| **PyTorch LSTM Classifier** | Sequence DL (Embedding 32 $\to$ LSTM 24 $\to$ 3) | 37.50% | 0.3333 | 0.3333 | 0.521 ms | 21,379 | 86.8 KB |

*Observation:* On a 25-sample training set, classical Naive Bayes matches or outperforms complex neural networks. Deep learning models require larger datasets to avoid memorizing small vocabulary distributions.

### Anomaly Detection Model (Evaluated Separately)
| Metric | LogAutoencoder (Linear 32 $\to$ 20 $\to$ 8 $\to$ 20 $\to$ 32) |
| :--- | :--- |
| **Task Formulation** | Unsupervised Anomaly Detection (Reconstruction Error MSE) |
| **Test Dataset** | 26 Quarantined Logs (2 Normal `INFO`, 24 Anomalous `WARN`/`ERR`) |
| **Statistical Baseline Threshold ($\tau$)** | `0.050527` (Uncalibrated Baseline) |
| **Anomaly Recall** | 0.00% (0 / 24 detected at this high threshold) |
| **Anomaly Precision** | 0.00% |
| **ROC-AUC** | 0.4167 |
| **Inference Latency** | 1.112 ms per log |
| **Parameters / Checkpoint Size** | 1,680 params / 10.4 KB |

*Task Separation Principle:* The Autoencoder solves an out-of-distribution reconstruction task, not a 3-class categorization task. It is evaluated under anomaly ranking metrics and cannot be directly compared using multiclass accuracy.

---

## 5. Optimization & Diagnostic Findings

### 1. Optimizer Comparison (SGD vs. Adam vs. AdamW)
- **AdamW (lr=0.01, wd=1e-3):** Converged rapidly to final cross-entropy loss `0.0003` with decoupled weight decay.
- **Adam (lr=0.01):** Converged rapidly to `0.0003` with standard coupled L2 regularization.
- **SGD (lr=0.05):** Required more epochs to overcome flat loss plateaus, converging to `0.1118`.

### 2. Batch Size Dynamics
- **Batch Size 2:** Noisiest gradient updates, fast wall-clock convergence per epoch.
- **Batch Size 8:** Optimal balance of stochastic gradient regularization and computational throughput.
- **Batch Size 16:** Smoothest loss curves, but required more epochs to break out of suboptimal initial states.

### 3. Hyperparameter Search Efficiency (Grid vs. Random Search)
- **Grid Search:** Evaluated 27 exhaustive combinations ($3 \times 3 \times 3$), reaching best validation loss `0.4241` ($\text{lr}=0.002, \text{hidden}=32, \text{wd}=0.01$).
- **Random Search:** Evaluated 9 random combinations (33.3% computational budget), reaching best validation loss `0.4837` ($\text{lr}=0.002, \text{hidden}=16, \text{wd}=0.0$).
- *Conclusion:* Random search discovered an architecture within `0.0596` loss of exhaustive search using only one-third of the compute budget.

---

## 6. Critical Statistical Principles & Limitations

1. **Test-Set Isolation:**
   - Test data must be treated as a sealed vault. Using test data to tune decision thresholds, early stopping patience, or hyperparameters causes data leakage and produces optimistically biased metrics.
2. **Educational Validation Set Limitation (N=6):**
   - The 6-sample validation split in `ml/log_dataset.csv` contains only 2 samples per class.
   - Each sample represents $16.7\%$ of the validation metric. Threshold calibration, probability scaling, and hyperparameter selection on 6 samples serve strictly as pedagogical proofs-of-concept.
3. **The Accuracy Paradox:**
   - In production environments where 95% of logs are `INFO`, a trivial dummy model predicting `INFO` always achieves 95% Accuracy, but has 0% Recall on critical `ERROR` outages. Evaluation must always report Precision, Recall, and PR-AUC.
4. **Anomaly Scores $\neq$ Calibrated Probabilities:**
   - Autoencoder reconstruction MSE is an unbounded $\ell_2$ distance, not a probability. Naive min-max normalization does not yield calibrated posterior probabilities $P(\text{anomaly}|x)$.

---

## 7. Execution & Verification Guide

Run from `D:\projects\AutoOps` in PowerShell using Python 3.12:

```powershell
# 1. Run Evaluation Fundamentals Demonstration
py -3.12 evaluation_optimization/evaluation_fundamentals.py

# 2. Run Classification Evaluation Metrics Demonstration
py -3.12 evaluation_optimization/classification_metrics.py

# 3. Run Deep Learning Training Diagnostics
py -3.12 evaluation_optimization/training_diagnostics.py

# 4. Run Fair Multi-Model Benchmark Workflow
py -3.12 evaluation_optimization/model_comparator.py

# 5. Run Controlled Optimization Experiments
py -3.12 evaluation_optimization/optimization_experiments.py

# 6. Run Threshold & Probability Analysis
py -3.12 evaluation_optimization/threshold_probability_analysis.py

# 7. Run Focused Evaluation Test Suite
py -3.12 -m pytest tests/test_model_evaluation.py

# 8. Run Full Regression Test Suite (All 43 tests across all phases)
py -3.12 -m pytest
```
