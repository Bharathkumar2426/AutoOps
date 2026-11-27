"""train_log_classifier.py - Complete Neural Network Training Pipeline.

AutoOps AI – Deep Learning: Neural Network Training

This practical script demonstrates an end-to-end production-style training pipeline:
1. Dataset Preparation:
   - 180 multi-dimensional log feature vectors representing 3 classes:
     INFO (0), WARNING (1), ERROR (2).
   - Features: [error_keyword_density, warning_keyword_density, response_latency_sec,
                memory_pressure_ratio, retry_rate, log_length_norm]
   - Stratified 80/20 Train / Validation split.
2. Architecture:
   - 3-Layer MLP (Input: 6 -> Hidden 1: 16 (ReLU) -> Hidden 2: 8 (ReLU) -> Output: 3 (Softmax))
3. Optimizer:
   - Mini-batch Adam Optimizer with decoupled L2 Weight Decay (AdamW style).
   - Inverted Dropout during training (p = 0.20).
4. Training Diagnostics:
   - Epoch-by-epoch tracking of Train Loss, Validation Loss, Train Accuracy, and Validation Accuracy.
   - Early Stopping monitoring Validation Loss with patience = 15.
5. Dual Architecture:
   - Pure NumPy implementation for immediate out-of-the-box execution.
   - Clean equivalent PyTorch Module (LogClassifierNN) definition included for PyTorch environments.
6. Visualization:
   - Saves complete 4-panel training history to outputs/training_history.png.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Fixed seed for reproducibility
np.random.seed(42)

CLASSES = ["INFO", "WARNING", "ERROR"]

print("=" * 75)
print("AUTOOPS AI – PRACTICAL NEURAL NETWORK TRAINING PIPELINE")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Dataset Generation: Realistic 180-Sample Log Telemetry Dataset
# ---------------------------------------------------------------------------
print("\n--- 1. DATASET PREPARATION ---")

def generate_log_dataset(samples_per_class=60):
    """
    Generates synthetic but realistic telemetry feature vectors:
    [err_density, warn_density, latency_s, ram_ratio, retries, length_norm]
    """
    # 1. INFO logs (low errors, low latency, normal RAM, 0 retries)
    info_x = np.column_stack([
        np.random.exponential(0.05, samples_per_class),          # err_density
        np.random.exponential(0.05, samples_per_class),          # warn_density
        np.random.uniform(0.05, 0.40, samples_per_class),         # latency_s
        np.random.uniform(0.20, 0.50, samples_per_class),         # ram_ratio
        np.zeros(samples_per_class),                             # retries
        np.random.uniform(0.3, 0.7, samples_per_class)           # length_norm
    ])
    info_y = np.zeros(samples_per_class, dtype=int)

    # 2. WARNING logs (low-med errors, high warn words, elevated latency, high RAM, occasional retry)
    warn_x = np.column_stack([
        np.random.exponential(0.15, samples_per_class),
        np.random.uniform(1.0, 3.5, samples_per_class),
        np.random.uniform(0.8, 3.5, samples_per_class),
        np.random.uniform(0.70, 0.92, samples_per_class),
        np.random.poisson(1.2, samples_per_class),
        np.random.uniform(0.5, 0.9, samples_per_class)
    ])
    warn_y = np.ones(samples_per_class, dtype=int)

    # 3. ERROR logs (high error words, extreme latency or timeout, critical RAM, multiple retries)
    err_x = np.column_stack([
        np.random.uniform(1.5, 5.0, samples_per_class),
        np.random.exponential(0.2, samples_per_class),
        np.random.uniform(3.0, 10.0, samples_per_class),
        np.random.uniform(0.85, 0.99, samples_per_class),
        np.random.poisson(3.5, samples_per_class),
        np.random.uniform(0.6, 1.0, samples_per_class)
    ])
    err_y = np.full(samples_per_class, 2, dtype=int)

    X_all = np.vstack([info_x, warn_x, err_x])
    y_all = np.concatenate([info_y, warn_y, err_y])

    # Shuffle dataset
    p = np.random.permutation(len(y_all))
    return X_all[p], y_all[p]

X_raw, y_raw = generate_log_dataset(samples_per_class=60)
N_TOTAL = len(y_raw)

# Standardize features (Zero mean, unit variance)
mean_vals = np.mean(X_raw, axis=0)
std_vals = np.std(X_raw, axis=0) + 1e-8
X_norm = (X_raw - mean_vals) / std_vals

# One-hot encode targets
Y_onehot = np.zeros((N_TOTAL, 3))
Y_onehot[np.arange(N_TOTAL), y_raw] = 1.0

# Stratified 80/20 train/validation split
val_mask = np.zeros(N_TOTAL, dtype=bool)
for c in range(3):
    c_indices = np.where(y_raw == c)[0]
    val_c = np.random.choice(c_indices, size=int(len(c_indices) * 0.20), replace=False)
    val_mask[val_c] = True

X_train, Y_train = X_norm[~val_mask], Y_onehot[~val_mask]
y_train_idx = y_raw[~val_mask]

X_val, Y_val = X_norm[val_mask], Y_onehot[val_mask]
y_val_idx = y_raw[val_mask]

print(f"Total Dataset : {N_TOTAL} log records (60 INFO, 60 WARNING, 60 ERROR)")
print(f"Training Set  : {len(X_train)} samples")
print(f"Validation Set: {len(X_val)} samples (20% held-out unseen evaluation)")
print(f"Input Features: 6 standardized metrics")

# ---------------------------------------------------------------------------
# 2. NumPy Multi-Layer Perceptron (MLP) Architecture
# ---------------------------------------------------------------------------
print("\n--- 2. MODEL ARCHITECTURE ---")
print("Layers: Input (6) -> Hidden 1 (16, ReLU + Dropout) -> Hidden 2 (8, ReLU) -> Output (3, Softmax)")

# He/Kaiming initialization
W1 = np.random.randn(6, 16) * np.sqrt(2.0 / 6)
b1 = np.zeros((1, 16))

W2 = np.random.randn(16, 8) * np.sqrt(2.0 / 16)
b2 = np.zeros((1, 8))

W3 = np.random.randn(8, 3) * np.sqrt(2.0 / 8)
b3 = np.zeros((1, 3))

# Initialize Adam moment caches
mW1, vW1 = np.zeros_like(W1), np.zeros_like(W1)
mb1, vb1 = np.zeros_like(b1), np.zeros_like(b1)
mW2, vW2 = np.zeros_like(W2), np.zeros_like(W2)
mb2, vb2 = np.zeros_like(b2), np.zeros_like(b2)
mW3, vW3 = np.zeros_like(W3), np.zeros_like(W3)
mb3, vb3 = np.zeros_like(b3), np.zeros_like(b3)

def relu(z): return np.maximum(0.0, z)
def softmax(z):
    ez = np.exp(z - np.max(z, axis=1, keepdims=True))
    return ez / np.sum(ez, axis=1, keepdims=True)

# ---------------------------------------------------------------------------
# 3. Training Loop with Mini-Batch Adam & Early Stopping
# ---------------------------------------------------------------------------
EPOCHS = 70
BATCH_SIZE = 24
LR = 0.015
L2_LAMBDA = 0.01
DROPOUT_P = 0.20
PATIENCE = 15

print(f"\n--- 3. TRAINING WITH MINI-BATCH ADAM (LR={LR}, Batch={BATCH_SIZE}, L2={L2_LAMBDA}) ---")

history = {
    "train_loss": [], "val_loss": [],
    "train_acc": [], "val_acc": []
}

best_val_loss = float("inf")
patience_counter = 0
best_model_weights = None
stopped_epoch = EPOCHS

t_step = 0
N_tr = len(X_train)
num_batches = int(np.ceil(N_tr / BATCH_SIZE))

for epoch in range(1, EPOCHS + 1):
    # Shuffle training data
    perm = np.random.permutation(N_tr)
    X_shuff = X_train[perm]
    Y_shuff = Y_train[perm]
    
    for b in range(num_batches):
        t_step += 1
        s_idx = b * BATCH_SIZE
        e_idx = min(s_idx + BATCH_SIZE, N_tr)
        xb, yb = X_shuff[s_idx:e_idx], Y_shuff[s_idx:e_idx]
        cur_batch_len = len(xb)
        
        # --- FORWARD PASS WITH DROPOUT ---
        Z1 = np.dot(xb, W1) + b1
        A1 = relu(Z1)
        drop_mask = (np.random.rand(*A1.shape) >= DROPOUT_P).astype(float)
        A1_drop = (A1 * drop_mask) / (1.0 - DROPOUT_P)
        
        Z2 = np.dot(A1_drop, W2) + b2
        A2 = relu(Z2)
        
        Z3 = np.dot(A2, W3) + b3
        Y_hat = softmax(Z3)
        
        # --- BACKPROPAGATION ---
        dZ3 = (Y_hat - yb) / cur_batch_len
        dW3 = np.dot(A2.T, dZ3) + L2_LAMBDA * W3
        db3 = np.sum(dZ3, axis=0, keepdims=True)
        
        dA2 = np.dot(dZ3, W3.T)
        dZ2 = dA2 * (Z2 > 0)
        dW2 = np.dot(A1_drop.T, dZ2) + L2_LAMBDA * W2
        db2 = np.sum(dZ2, axis=0, keepdims=True)
        
        dA1 = np.dot(dZ2, W2.T)
        dA1 = (dA1 * drop_mask) / (1.0 - DROPOUT_P)
        dZ1 = dA1 * (Z1 > 0)
        dW1 = np.dot(xb.T, dZ1) + L2_LAMBDA * W1
        db1 = np.sum(dZ1, axis=0, keepdims=True)
        
        # --- ADAM OPTIMIZER STEP ---
        for param, grad, m_buf, v_buf in [
            (W1, dW1, mW1, vW1), (b1, db1, mb1, vb1),
            (W2, dW2, mW2, vW2), (b2, db2, mb2, vb2),
            (W3, dW3, mW3, vW3), (b3, db3, mb3, vb3)
        ]:
            m_buf[:] = 0.90 * m_buf + 0.10 * grad
            v_buf[:] = 0.999 * v_buf + 0.001 * (grad ** 2)
            m_hat = m_buf / (1.0 - (0.90 ** t_step))
            v_hat = v_buf / (1.0 - (0.999 ** t_step))
            param -= (LR / (np.sqrt(v_hat) + 1e-8)) * m_hat

    # --- EVALUATION (NO DROPOUT) ---
    # Training Metrics
    A1_tr = relu(np.dot(X_train, W1) + b1)
    A2_tr = relu(np.dot(A1_tr, W2) + b2)
    Y_hat_tr = softmax(np.dot(A2_tr, W3) + b3)
    tr_loss = -np.mean(np.sum(Y_train * np.log(np.clip(Y_hat_tr, 1e-15, 1.0)), axis=1))
    tr_acc = np.mean(np.argmax(Y_hat_tr, axis=1) == y_train_idx) * 100
    
    # Validation Metrics
    A1_v = relu(np.dot(X_val, W1) + b1)
    A2_v = relu(np.dot(A1_v, W2) + b2)
    Y_hat_v = softmax(np.dot(A2_v, W3) + b3)
    val_loss = -np.mean(np.sum(Y_val * np.log(np.clip(Y_hat_v, 1e-15, 1.0)), axis=1))
    val_acc = np.mean(np.argmax(Y_hat_v, axis=1) == y_val_idx) * 100
    
    history["train_loss"].append(tr_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(tr_acc)
    history["val_acc"].append(val_acc)
    
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:2d}/{EPOCHS} | Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f} | Train Acc: {tr_acc:5.1f}% | Val Acc: {val_acc:5.1f}%")
        
    # Early Stopping Check
    if val_loss < best_val_loss - 1e-3:
        best_val_loss = val_loss
        patience_counter = 0
        best_model_weights = (W1.copy(), b1.copy(), W2.copy(), b2.copy(), W3.copy(), b3.copy())
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            stopped_epoch = epoch
            print(f"\n[Early Stopping Triggered at Epoch {epoch}]: Restoring optimal checkpoint.")
            W1, b1, W2, b2, W3, b3 = best_model_weights
            break

# Final validation evaluation
A1_f = relu(np.dot(X_val, W1) + b1)
A2_f = relu(np.dot(A1_f, W2) + b2)
Y_hat_f = softmax(np.dot(A2_f, W3) + b3)
final_val_acc = np.mean(np.argmax(Y_hat_f, axis=1) == y_val_idx) * 100

print(f"\nFinal Converged Validation Accuracy: {final_val_acc:.2f}%")

# ---------------------------------------------------------------------------
# 4. Optional PyTorch Reference Implementation
# ---------------------------------------------------------------------------
print("\n--- 4. PYTORCH EQUIVALENT SPECIFICATION ---")
print("""For environments with PyTorch installed, this exact architecture corresponds to:

import torch
import torch.nn as nn

class LogClassifierNN(nn.Module):
    def __init__(self, input_dim=6, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(p=0.20),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, num_classes)
        )
    def forward(self, x):
        return self.net(x)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=0.01)
""")

# ---------------------------------------------------------------------------
# 5. Visualizing Training History
# ---------------------------------------------------------------------------
print("--- 5. GENERATING TRAINING HISTORY PLOT ---")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))
fig.suptitle("AutoOps AI – Practical Neural Network Training History", fontsize=14, fontweight="bold")

actual_epochs = range(1, len(history["train_loss"]) + 1)

# Left: Loss
ax1.plot(actual_epochs, history["train_loss"], "b-", label="Training Loss", linewidth=2.2)
ax1.plot(actual_epochs, history["val_loss"], "r--", label="Validation Loss", linewidth=2.2)
ax1.set_title("Categorical Cross-Entropy Loss over Epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Right: Accuracy
ax2.plot(actual_epochs, history["train_acc"], "b-", label="Training Accuracy", linewidth=2.2)
ax2.plot(actual_epochs, history["val_acc"], "r--", label="Validation Accuracy", linewidth=2.2)
ax2.set_title("Classification Accuracy (%) over Epochs")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.set_ylim(40, 105)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = OUTPUTS_DIR / "training_history.png"
plt.savefig(plot_path, dpi=160)
plt.close(fig)

print(f"Chart saved successfully to: {plot_path}")
print("\n" + "=" * 75)
print("TRAINING PIPELINE COMPLETE: Model trained, validated, and visual history exported.")
print("=" * 75)
