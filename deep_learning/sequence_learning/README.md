# AutoOps AI – Complete Sequence Learning and LSTM Implementation

## 1. Overview & Objective

This module delivers the complete **Sequence Learning, Recurrent Neural Network (RNN), and Long Short-Term Memory (LSTM) Architecture** for the AutoOps AI platform.

Unlike bag-of-words or TF-IDF models that treat log messages as an unordered bag of tokens, sequence models process log text step-by-step as an **ordered temporal sequence**:

$$x = [w_1, w_2, w_3, \dots, w_T]$$

This allows the network to learn contextual syntax, compound phrases (e.g. `"failed to acquire connection"` vs `"connection established"`), and temporal state transitions essential for intelligent software quality telemetry.

---

## 2. Directory Structure

```text
deep_learning/sequence_learning/
├── README.md                 # Complete architectural documentation & guide
├── tokenizer.py              # Log-specialized text tokenization engine
├── vocabulary.py             # Vocabulary builder with <PAD>=0, <UNK>=1, and serialization
├── sequence_pipeline.py      # Padding, numericalization, dataset splits, and DataLoaders
├── rnn_fundamentals.py       # Basic Recurrent Neural Network architecture & step-by-step trace
├── lstm_fundamentals.py      # Dual-state LSTM gates demonstration & tensor dimension analysis
├── lstm_model.py             # PyTorch LogClassifierLSTM architecture definition
├── train_lstm.py             # Epoch training, AdamW, Early Stopping, and checkpoint persistence
├── evaluate_lstm.py          # Classification metrics, confusion matrix, and sample post-mortem
├── predict_lstm.py           # Standalone inference CLI with raw softmax score reporting
├── compare_all_models.py     # Fair 3-way benchmark: Naive Bayes vs. PyTorch MLP vs. PyTorch LSTM
└── outputs/
    ├── log_vocab.json                 # Serialized JSON vocabulary artifact
    ├── lstm_log_classifier.pt         # Best-performing LSTM state dict checkpoint
    ├── lstm_training_curves.png       # Loss and accuracy progression plots
    ├── lstm_confusion_matrix.png      # Test set confusion matrix visualization
    ├── lstm_evaluation_report.json    # Full test metrics and sample-wise post-mortem
    ├── baseline_ml_classifier.joblib  # Fair comparative 25-sample Naive Bayes baseline
    └── three_way_model_comparison.json# 3-way comparative benchmark metrics table
```

---

## 3. Recurrent Neural Network (RNN) Fundamentals

### Bag-of-Words / TF-IDF vs. Recurrent Sequence Networks
- **Bag-of-Words / TF-IDF (MLP):** Aggregates token frequencies across the entire log message into an unordered vector. Information flows statically in one direction. Word order is discarded, so `"service failed to start"` and `"start to failed service"` yield identical feature representations.
- **Recurrent Network (RNN/LSTM):** Processes sequential inputs $(x_1, x_2, \dots, x_T)$ step-by-step. Maintains a continuous **hidden state** ($h_t$) acting as an internal working memory that is explicitly conditioned on the temporal sequence of preceding words:

$$h_t = \tanh(W_{ih} x_t + b_{ih} + W_{hh} h_{t-1} + b_{hh})$$

### Tensor Dimensions (`batch_first=True`)
- **Input Tensor ($X$):** `(Batch_Size, Seq_Len, Input_Dim)`
- **Initial Hidden State ($h_0$):** `(Num_Layers, Batch_Size, Hidden_Dim)`
- **All Steps Output:** `(Batch_Size, Seq_Len, Hidden_Dim)`
- **Final Hidden State ($h_n$):** `(Num_Layers, Batch_Size, Hidden_Dim)`

---

## 4. Long Short-Term Memory (LSTM) Architecture

### The Vanishing Gradient Problem
In ordinary RNNs, computing gradients over many time steps involves repeated matrix multiplications with $W_{hh}$. If eigenvalues of $W_{hh} < 1$, gradients shrink exponentially to zero, preventing the network from connecting distant words to later errors.

### The LSTM Solution: Dual Memory & Three Gating Mechanisms
LSTM solves this by maintaining a separate **Cell State ($C_t$)** (linear constant-error carousel) regulated by three gates:

```text
               ┌───────────────────────────────┐
               │    Cell State C_{t-1}         │
               └───────────────┬───────────────┘
                               │
            ┌──────────────────┴──────────────────┐
            ▼                                     ▼
     ┌─────────────┐                       ┌─────────────┐
     │ Forget Gate │                       │  Input Gate │
     │     f_t     │                       │     i_t     │
     └──────┬──────┘                       └──────┬──────┘
            │                                     │  * Candidate ~C_t
            ▼                                     ▼
     [f_t * C_{t-1}]          +            [i_t * ~C_t]
            │                                     │
            └──────────────────┬──────────────────┘
                               │
                               ▼
               ┌───────────────────────────────┐
               │       Cell State C_t          │
               └───────────────┬───────────────┘
                               │
                               ▼ tanh(C_t)
                        ┌─────────────┐
                        │ Output Gate │
                        │     o_t     │
                        └──────┬──────┘
                               │
                               ▼
               ┌───────────────────────────────┐
               │      Hidden State h_t         │
               └───────────────────────────────┘
```

1. **Forget Gate ($f_t$):** $\sigma(W_f x_t + U_f h_{t-1} + b_f)$ — Decides what to drop from memory.
2. **Input Gate ($i_t$):** $\sigma(W_i x_t + U_i h_{t-1} + b_i)$ — Decides what new information to write.
3. **Candidate State ($\tilde{C}_t$):** $\tanh(W_c x_t + U_c h_{t-1} + b_c)$ — Generates candidate information.
4. **Cell State Update ($C_t$):** $f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$ — Pure additive linear update.
5. **Output Gate ($o_t$):** $\sigma(W_o x_t + U_o h_{t-1} + b_o)$ — Decides what part of $C_t$ to reveal.
6. **Hidden State ($h_t$):** $o_t \odot \tanh(C_t)$ — Working memory emitted to next step or classifier.

---

## 5. Log Classifier Architecture (`LogClassifierLSTM`)

```text
[Input Tensor] (Batch Size, 12 integer token IDs)
      │
      ▼
┌─────────────────────────────────┐
│ nn.Embedding(Vocab, 32)         │  padding_idx = 0 (Zero gradient for <PAD>)
└──────────────┬──────────────────┘
      │
      ▼ (Batch, 12, 32)
┌─────────────────────────────────┐
│ nn.LSTM(32, 24, batch_first)    │  1 Recurrent Layer (4 Gates)
└──────────────┬──────────────────┘
      │
      ▼ (Final hidden state h_n[-1]: Batch, 24)
┌─────────────────────────────────┐
│ Dropout(p = 0.30)               │  Regularization against overfitting
└──────────────┬──────────────────┘
      │
      ▼
┌─────────────────────────────────┐
│ nn.Linear(24, 3)                │  Maps to [INFO, WARNING, ERROR]
└──────────────┬──────────────────┘
      │
      ▼
[Logits] (Batch Size, 3) -> nn.CrossEntropyLoss
```

- **Vocab Size:** ~164 tokens.
- **Total Parameters:** ~10,800 trainable parameters.

---

## 6. Strict Leak-Free Dataset Partitioning

- **Total Dataset:** 39 authentic log records (`ml/log_dataset.csv`).
- **Quarantined Held-Out Test Set:** 8 samples (20% stratified: 3 INFO, 3 WARNING, 2 ERROR).
- **Quarantined Validation Set:** 6 samples (stratified: 2 INFO, 2 WARNING, 2 ERROR) used **strictly for early stopping**.
- **Training Partition:** 25 samples used strictly to fit vocabulary and train models.

---

## 7. Execution & Manual Verification Commands

Run all commands from `D:\projects\AutoOps` in PowerShell using Python 3.12:

### Step 1: Verify RNN Fundamentals & Information Flow
```powershell
py -3.12 deep_learning/sequence_learning/rnn_fundamentals.py
```
*Expected: Traces hidden state evolution step-by-step across time steps.*

### Step 2: Verify LSTM Architecture & Dual State Mechanics
```powershell
py -3.12 deep_learning/sequence_learning/lstm_fundamentals.py
```
*Expected: Traces Forget, Input, Output gates, and dual states $(h_t, C_t)$.*

### Step 3: Train the LSTM Log Classifier
```powershell
py -3.12 deep_learning/sequence_learning/train_lstm.py
```
*Expected: Trains on 25 samples, monitors validation loss on 6 samples with AdamW and Early Stopping, and saves `outputs/lstm_log_classifier.pt`.*

### Step 4: Evaluate the LSTM on the Held-Out Test Set
```powershell
py -3.12 deep_learning/sequence_learning/evaluate_lstm.py
```
*Expected: Evaluates strictly on the 8 held-out test samples, prints classification report, confusion matrix, sample-wise post-mortem, and saves `outputs/lstm_confusion_matrix.png`.*

### Step 5: Test Standalone Inference CLI
```powershell
py -3.12 deep_learning/sequence_learning/predict_lstm.py "Database connection pool exhausted: failed to acquire connection"
```
*Expected: Displays tokenized sequence, padded IDs, predicted class `[ERROR]`, and uncalibrated class softmax scores.*

### Step 6: Run Fair 3-Way Comparative Benchmark
```powershell
py -3.12 deep_learning/sequence_learning/compare_all_models.py
```
*Expected: Head-to-head comparison table of Naive Bayes vs. PyTorch MLP vs. PyTorch LSTM across identical 25 train and 8 test samples.*

### Step 7: Run Unit Test Suite
```powershell
py -3.12 -m pytest tests/test_sequence_learning.py
```
*Expected: Runs and passes all 7 focused sequence and LSTM unit tests.*

### Step 8: Run Full Project Regression Test Suite
```powershell
py -3.12 -m pytest
```
*Expected: Confirms that all 15 Phase 2 and Phase 3 tests plus new tests remain green.*

---

## 8. Statistical Limitations & Engineering Disclaimer

1. **Dataset Size (39 records):**
   - On 25 training samples, neural architectures (MLP ~3,000 params, LSTM ~10,800 params) have far more capacity than data.
   - Naive Bayes relies on count priors that act as natural regularizers, making it highly competitive on microscopic datasets.
   - Sequence models like LSTM demonstrate architectural value when scaled to thousands of logs where temporal transitions matter.
2. **Softmax Calibration:**
   - Output softmax scores reflect relative activation magnitude and are **uncalibrated**. They must not be interpreted as mathematical Bayesian probabilities.
