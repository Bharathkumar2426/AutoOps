# AutoOps AI – Phase 4.6: Anomaly Detection Using Autoencoders

## 1. Overview & Pedagogical Scope

Phase 4.6 delivers an unsupervised **Autoencoder-Based Anomaly Detection Pipeline** for software log messages in the AutoOps AI platform.

### Unsupervised Anomaly Detection vs. Supervised Classification
- **Supervised Classification (Phases 3, 4.4, 4.5):**
  - Requires pre-labeled training instances across all log classes (`INFO`, `WARNING`, `ERROR`).
  - Capable of distinguishing known classes when ample training data exists, but unable to detect novel zero-day failure patterns.
- **Unsupervised Autoencoder Anomaly Detection (Phase 4.6):**
  - Trained **strictly and exclusively on normal operational telemetry** (`INFO`).
  - Encodes continuous log vectors through a low-dimensional bottleneck ($z \in \mathbb{R}^8$) and learns to reconstruct them.
  - Anomaly scoring is based on reconstruction discrepancy (MSE) between input $x$ and reconstructed output $\hat{x}$.

---

## 2. Directory Structure

```text
deep_learning/anomaly_detection/
├── README.md                      # Comprehensive documentation, empirical results & limitations
├── autoencoder_model.py           # PyTorch Autoencoder architecture (Encoder, Bottleneck, Decoder)
├── anomaly_pipeline.py            # Deterministic projection pipeline & leak-free data partitioning
├── train_autoencoder.py           # Unsupervised training loop on normal logs with OOF baseline
├── threshold_selector.py          # Data-driven threshold selection & honest validation separation audit
├── evaluate_anomaly.py            # Comparative benchmark evaluation & scientific diagnostic report
├── detect_anomalies.py            # Standalone CLI for scoring custom raw log messages
└── outputs/
    ├── embedding_config.json          # Configuration metadata for continuous projection
    ├── log_autoencoder.pt             # Trained Autoencoder checkpoint + latent centroid + OOF stats
    ├── anomaly_threshold.json         # Persisted anomaly thresholds + validation separation audit
    ├── reconstruction_curves.png      # Train vs. Validation reconstruction loss curves
    ├── reconstruction_error_dist.png  # Diagnostic scatter plots (Reconstruction MSE & Combined score)
    └── anomaly_evaluation_report.json # Detailed comparative evaluation metrics, root cause & audit
```

---

## 3. Architecture & Mathematical Foundation

```text
Input Continuous Vector x (Deterministic Projection, D=32)
      │
      ▼  [ENCODER]
┌─────────────────────────────────┐
│ Linear(32, 20) + Tanh + Dropout │  Hidden compression layer (no BatchNorm)
└──────────────┬──────────────────┘
      │
      ▼
┌─────────────────────────────────┐
│ Linear(20, 8) + Tanh            │  Bottleneck Latent Space z in [-1, +1]
└──────────────┬──────────────────┘
      │
      ▼  [DECODER]
┌─────────────────────────────────┐
│ Linear(8, 20) + Tanh + Dropout  │  Reconstruction expansion layer
└──────────────┬──────────────────┘
      │
      ▼
┌─────────────────────────────────┐
│ Linear(20, 32)                  │  Reconstructed Vector x_hat
└──────────────┬──────────────────┘
      │
      ▼
Loss = nn.MSELoss()(x_hat, x)
```

- **Why BatchNorm was Removed:** In small datasets (9 normal training samples with batch size 4), the final mini-batch has size $N=1$. `nn.BatchNorm1d` crashes due to division-by-zero variance calculations ($N-1=0$). Clean linear projections with `Tanh` activations provide stable, crash-free execution across all batch sizes.
- **Continuous Text Representation:**
  - Tokenization via `LogTokenizer`.
  - Normalized term frequencies mapped to $\mathbb{R}^{32}$ via a deterministic Gaussian projection matrix $R \sim \mathcal{N}(0, 1/\sqrt{32})$ with fixed seed 42 (Johnson-Lindenstrauss lemma), followed by L2 normalization.
  - Unknown words map to index 1 (`<UNK>`), producing non-zero unit vectors rather than collapsing to zero.
- **Reproducibility Controls:**
  - Fixed seeds across Python (`np.random.seed(42)`, `torch.manual_seed(42)`).
  - Explicit `torch.Generator().manual_seed(42)` passed to `DataLoader(..., shuffle=True)`.
  - Deterministic fold seeds during cross-validation guarantee identical checkpoints, latent centroids, and OOF stats across runs.

---

## 4. Empirical Evaluation Results (Quarantined Test Set)

The quarantined test dataset contains **2 Normal Test Logs** (`INFO`) and **24 Anomalous Test Logs** (`WARNING` and `ERROR`), evaluated blindly without using test labels for training or threshold calibration.

| Metric | Method 1: Pure Reconstruction MSE | Method 2: Combined Scoring (Recon + Latent Dev) |
| :--- | :--- | :--- |
| **Threshold ($\tau$)** | `0.054146` (Uncalibrated Baseline) | `0.052741` (Uncalibrated Baseline) |
| **Accuracy** | 7.69% | 11.54% |
| **Precision** | 0.00% | 100.00% |
| **Recall** | **0.00% (0 / 24)** | **4.17% (1 / 24)** |
| **F1-Score** | 0.0000 | 0.0800 |
| **ROC-AUC** | **0.5417** | **0.2708** |
| **Confusion Matrix** | $\text{TP}=0, \text{TN}=2, \text{FP}=0, \text{FN}=24$ | $\text{TP}=1, \text{TN}=2, \text{FP}=0, \text{FN}=23$ |
| **Validation Separation** | **0 / 2 Anomalies Detected** | **0 / 2 Anomalies Detected** |

---

## 5. Root Cause Analysis & Scientific Investigation

### 1. Why Combined Scoring Degrades ROC-AUC (0.2708 vs. 0.5417)
- Combined scoring incorporates bottleneck distance from the normal training latent centroid:
  $$\text{Score}_{\text{comb}} = \text{MSE}(x, \hat{x}) + 0.5 \cdot \|z(x) - \mu_{z,\text{normal}}\|_2^2$$
- In standard unsupervised autoencoders, the latent space $z$ has **no contrastive or margin regularization**. The encoder is only penalized for reconstruction loss on normal training logs.
- Consequently, out-of-distribution anomaly logs (such as broker connection failures or unhandled deadlocks) often project to latent coordinates that happen to be *closer* to $\mu_z$ than certain legitimate normal test logs (whose operational vocabulary naturally deviates from the 9 training logs).
- Adding latent centroid distance penalizes normal logs *more* than it penalizes multiple anomalous logs, **inverting the score ranking** and dropping ROC-AUC below random chance to **0.2708**.
- **Conclusion:** Latent bottleneck distance without contrastive supervision is not an effective anomaly scoring metric and should not be assumed to improve performance.

### 2. Why Validation Separation Failed (0 / 2 Detected)
- Normal validation reconstruction scores: `[0.007779, 0.037976]`.
- Anomalous validation reconstruction scores: `[0.002543, 0.035630]`.
- Both anomalous validation logs produced reconstruction errors *within or below* the range of routine normal operational logs.
- Because the threshold sits at $\tau = 0.054146$ (derived from normal variance to prevent false alarms), neither anomaly crossed the threshold.
- `threshold_selector.py` explicitly marks this as `calibration_status: "FAILED_VALIDATION_SEPARATION"` and documents that the thresholds are uncalibrated experimental baselines.

---

## 6. Implementation Correctness vs. Detection Effectiveness

A core principle of AutoOps AI is scientific rigor: **never conflating implementation correctness with statistical detection effectiveness**.

1. **Implementation Correctness: [VERIFIED & PROVEN]**
   - The entire pipeline is mathematically sound, modular, and leak-free.
   - Text projection, model serialization, checkpoint shape validation, single-sample batching, out-of-fold cross-validation, CLI inference, and automated test suites execute flawlessly with 100% reproducibility.
2. **Detection Effectiveness: [INSUFFICIENT DUE TO DATASET SIZE]**
   - With only 9 normal training logs, the autoencoder learns an informative but tiny subspace.
   - Unseen normal logs and novel failure logs exhibit overlapping reconstruction errors.
   - Achieving robust production anomaly detection requires hundreds or thousands of normal operational logs. Reporting this limitation honestly is a core engineering requirement.

---

## 7. Execution Commands & Verification Guide

Run all commands from `D:\projects\AutoOps` in PowerShell using Python 3.12:

### Step 1: Verify Autoencoder Architecture & Batch Size 1
```powershell
py -3.12 deep_learning/anomaly_detection/autoencoder_model.py
```
*Expected: Verifies forward pass, bottleneck compression to 8 dimensions, $N=1$ batch pass, and dual scoring.*

### Step 2: Verify Continuous Projection Pipeline
```powershell
py -3.12 deep_learning/anomaly_detection/anomaly_pipeline.py
```
*Expected: Confirms dataset partitioning (9 train, 2 val, 2 test normal; 2 val, 24 test anomalies) and L2-normalized 32-dim vectors.*

### Step 3: Train Autoencoder & Compute OOF Baseline
```powershell
py -3.12 deep_learning/anomaly_detection/train_autoencoder.py
```
*Expected: Runs 3-fold OOF cross validation, trains on 9 normal logs without crashing, computes normal latent centroid, saves `outputs/log_autoencoder.pt`, and plots `outputs/reconstruction_curves.png`.*

### Step 4: Calibrate Anomaly Thresholds & Audit Validation Separation
```powershell
py -3.12 deep_learning/anomaly_detection/threshold_selector.py
```
*Expected: Computes $\tau_{\text{recon}}$ and $\tau_{\text{comb}}$, reports validation separation failure (0/2 detected), and saves `outputs/anomaly_threshold.json` with uncalibrated baseline status.*

### Step 5: Evaluate on Held-Out Test Data
```powershell
py -3.12 deep_learning/anomaly_detection/evaluate_anomaly.py
```
*Expected: Prints comparative table for Method 1 and Method 2, prints diagnostic analysis, saves `outputs/reconstruction_error_dist.png`, and writes `outputs/anomaly_evaluation_report.json`.*

### Step 6: Test CLI Inference on Custom Logs
```powershell
py -3.12 deep_learning/anomaly_detection/detect_anomalies.py "Scheduled health check passed for all microservices"
py -3.12 deep_learning/anomaly_detection/detect_anomalies.py "Database connection failed: connection pool exhausted"
py -3.12 deep_learning/anomaly_detection/detect_anomalies.py "Out of memory error: JVM heap space exhausted"
```
*Expected: Outputs token diagnostics, reconstruction MSE, combined score, threshold deltas, and advisory notice.*

### Step 7: Run Focused Anomaly Detection Unit & Integration Tests
```powershell
py -3.12 -m pytest tests/test_anomaly_detection.py
```
*Expected: All 10 unit and integration tests pass.*

### Step 8: Run Full Project Regression Test Suite
```powershell
py -3.12 -m pytest
```
*Expected: All 32 tests (15 Phase 2/3 + 7 Phase 4.5 + 10 Phase 4.6) pass cleanly.*
