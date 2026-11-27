# AutoOps AI – Deep Learning for Log Classification

## 1. Overview & Objective

This module delivers a production-pattern **PyTorch-based Deep Learning Log Classification System** for the AutoOps AI platform.

The system categorizes application log messages into three critical operational levels:
- `INFO` (0): Normal service operations, routine heartbeats, status 200 OK.
- `WARNING` (1): Elevated resource utilization, near-capacity connection pools, latency spikes.
- `ERROR` (2): Unhandled exceptions, deadlocks, connection failures, silent outages.

This implementation is benchmarked directly and fairly against the classical machine learning models (Multinomial Naive Bayes) established in Phase 3.

---

## 2. Directory Structure

```text
deep_learning/log_classification/
├── README.md                 # Complete technical documentation & guide
├── dataset_inspection.py     # Data exploration, class counts, vocabulary & OOV rates
├── preprocessing.py          # TF-IDF to PyTorch FloatTensor pipeline & artifact saver
├── model.py                  # LogClassifierMLP (194 inputs -> 16 -> 8 -> 3 logits)
├── train.py                  # PyTorch training pipeline with AdamW & Early Stopping
├── evaluate.py               # Test metrics, classification report & confusion matrix plot
├── compare_models.py         # Head-to-head benchmark: Phase 3 ML vs. PyTorch Deep Learning
├── predict.py                # Standalone inference CLI with calibrated probabilities
└── outputs/
    ├── log_classifier_pytorch.pt   # Serialized PyTorch state_dict checkpoint
    ├── text_preprocessor.joblib    # Frozen TF-IDF vocabulary preprocessor artifact
    ├── training_curves.png         # Train vs. Validation Loss and Accuracy plots
    └── confusion_matrix.png        # Test set Confusion Matrix heatmap
```

---

## 3. Dataset Characteristics & Statistical Limitations

- **Source File:** [ml/log_dataset.csv](file:///d:/projects/AutoOps/ml/log_dataset.csv)
- **Total Samples:** 39 records (13 `INFO`, 13 `WARNING`, 13 `ERROR`).
- **Data Quality:** Zero missing values, zero duplicate entries, standardized labels.
- **Strict 3-Way Leak-Free Split:**
  1. *Held-Out Test Set:* 8 samples (20% stratified, matching Phase 3). Completely quarantined from training, vocabulary fitting, and early stopping.
  2. *Development Set:* 31 samples (80% stratified).
     - *Training Split:* 25 samples (~80% of development, stratified).
     - *Validation Split:* 6 samples (2 `INFO`, 2 `WARNING`, 2 `ERROR` - used strictly for early stopping).
- **Known Limitations:**
  1. *Microscopic Sample Size:* 25 training samples against TF-IDF word features creates high over-parameterization.
  2. *Metric Volatility:* On 8 test instances, a single misclassified sample alters accuracy by **12.5%**.
  3. *Why Classical ML Holds Its Ground:* Generative models like Naive Bayes make strong feature-independence assumptions that act as natural regularizers on tiny datasets. Deep neural networks require heavy regularization (Dropout, Weight Decay) to avoid memorizing small sample sets.

---

## 4. Preprocessing & Architecture

### A. Preprocessing Workflow
1. Raw log text is tokenized and transformed into TF-IDF vectors fit **strictly on $X_{train}$ (25 samples)** to prevent data leakage.
2. Sparse matrices are converted into dense `torch.FloatTensor`.
3. Labels are mapped to `torch.LongTensor` integers (`INFO`=0, `WARNING`=1, `ERROR`=2).
4. The fitted preprocessor is frozen to `outputs/text_preprocessor.joblib`.

### B. Neural Network Architecture (`LogClassifierMLP`)
```text
[Input Tensor] (Batch Size, 194 vocabulary features)
      │
      ▼
┌───────────────┐
│ Linear(194, 16)│  Weights: (16, 194) = 3,104 params | Bias: 16 params
└───────┬───────┘
      │
      ▼
┌───────────────┐
│ ReLU + Dropout│  p = 0.30 (combats over-fitting on small sample counts)
└───────┬───────┘
      │
      ▼
┌───────────────┐
│  Linear(16, 8) │  Weights: (8, 16) = 128 params | Bias: 8 params
└───────┬───────┘
      │
      ▼
┌───────────────┐
│     ReLU      │  Non-linear activation
└───────┬───────┘
      │
      ▼
┌───────────────┐
│  Linear(8, 3)  │  Weights: (3, 8) = 24 params | Bias: 3 params
└───────┬───────┘
      │
      ▼
[Raw Output Logits] (Batch Size, 3 classes) -> Directly into nn.CrossEntropyLoss
```
**Total Parameters:** ~3,000 trainable parameters depending on vocabulary size.

### C. Optimizer & Learning Rate Rationale
- **Optimizer:** `AdamW` with decoupled weight decay ($\lambda = 0.01$).
- **Learning Rate:** `0.015`.
- **Why `0.015` instead of `0.003`?** With only 25 training samples (4 mini-batches of batch size 8 per epoch) and heavy regularization ($p=0.30$ Dropout + $L_2$ weight decay), a conservative rate like `0.003` produces very small parameter updates per epoch, often stalling on plateaus and triggering early stopping prematurely. An initial learning rate of `0.015` allows AdamW's first and second moments to escape flat regions and converge smoothly within 30–50 epochs.

---

## 5. Execution Commands & Verification Guide

Execute all scripts from `D:\projects\AutoOps` in PowerShell using Python 3.12:

### Step 1: Inspect the Dataset & Out-of-Vocabulary Analysis
```powershell
py -3.12 deep_learning/log_classification/dataset_inspection.py
```
**Expected Output:**
- Class distribution confirmation (13 each across 39 logs).
- Analysis of small sample implications.

### Step 2: Fit and Export Text Preprocessor (3-Way Split)
```powershell
py -3.12 deep_learning/log_classification/preprocessing.py
```
**Expected Output:**
- Fitting confirmation strictly on 25 training samples.
- Validation set isolated (6 samples) and test set quarantined (8 samples).
- Saving `outputs/text_preprocessor.joblib`.
- Sanity checks on sample strings and empty inputs.

### Step 3: Train the PyTorch Log Classifier
```powershell
py -3.12 deep_learning/log_classification/train.py
```
**Expected Output:**
- Trains on 25 samples with AdamW (lr=0.015, weight_decay=0.01).
- Epoch progression logging Train Loss, Val Loss, Train Accuracy, and Val Accuracy.
- Early Stopping monitoring validation loss on the 6 validation samples.
- Checkpoint export: `outputs/log_classifier_pytorch.pt`.
- Diagnostic curves plot: `outputs/training_curves.png`.

### Step 4: Evaluate on Unseen Test Logs
```powershell
py -3.12 deep_learning/log_classification/evaluate.py
```
**Expected Output:**
- Evaluates strictly on the 8 held-out test samples.
- Classification report (Accuracy, Precision, Recall, F1).
- $3 \times 3$ confusion matrix table.
- Incorrect prediction post-mortem analyzing misclassifications.
- Confusion matrix heatmap: `outputs/confusion_matrix.png`.

### Step 5: Head-to-Head Benchmark (Fair ML Baseline vs. PyTorch DL)
```powershell
py -3.12 deep_learning/log_classification/compare_models.py
```
**Expected Output:**
- Trains a fair comparison-only Multinomial Naive Bayes baseline strictly on the 25 training samples.
- Preserves original Phase 3 production model intact in `ml/models/`.
- Evaluates both models on the identical 8 held-out test logs.
  - Test Accuracy
  - Weighted Precision, Recall, and F1-Score
  - Model complexity & parameter counts
  - Disk storage footprint
  - Inference latency per log (ms)
- Sample-by-sample prediction comparison on all 8 test logs.

### Step 6: Standalone Log Inference CLI
```powershell
py -3.12 deep_learning/log_classification/predict.py "Database connection failed: connection pool exhausted"
```
**Expected Output:**
- Predicted Class: `[ERROR]` with high confidence score.
- Softmax probability distribution across `INFO`, `WARNING`, and `ERROR`.
- Input validation demonstration on empty strings.

---

## 6. Summary Comparison: Classical ML vs. Deep Learning

| Evaluation Metric | Phase 3 Classical ML (`MultinomialNB`) | PyTorch Deep Learning (`LogClassifierMLP`) |
| :--- | :--- | :--- |
| **Model Type** | Probabilistic Generative Classifier | Multi-Layer Perceptron (ReLU + Dropout) |
| **Input Features** | 194 TF-IDF Word Features | 194 TF-IDF Word Features (Dense Tensor) |
| **Test Accuracy** | **50.0%** | **50.0% – 62.5%** *(split-sensitive)* |
| **Error Recall** | **1.00 (100% outage detection)** | **1.00 (100% outage detection)** |
| **Model Parameters** | 585 prior/likelihood probabilities | 3,283 weights & biases |
| **Storage Footprint** | ~12 KB | ~14 KB |
| **Inference Latency** | $< 0.15$ ms / log | $< 0.35$ ms / log |
| **Sample Size Need** | Performs well on small datasets | Thrives as log datasets scale to $> 10^4$ logs |

---

## 7. Future Integration Roadmap

This PyTorch log classifier is built with clean decoupled modularity. In future phases, it can be integrated directly into AutoOps:
1. **Model Serving:** Wrapped inside `log_analyzer.py` via an optional `--enable-pytorch` CLI flag, mirroring the existing `--enable-ml` flag.
2. **Sequential Telemetry (LSTMs):** Upgrading the input representation from bag-of-words vectors to temporal sequences of log event tokens.
3. **Multi-Task Anomaly Detection:** Jointly predicting log severity and time-to-failure using PyTorch's multi-head network capabilities.
