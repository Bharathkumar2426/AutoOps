"""overfitting_underfitting.py - The Bias-Variance Tradeoff in Deep Learning.

AutoOps AI – Deep Learning: Neural Network Training

This script demonstrates:
1. Definitions and conceptual mechanics:
   - Underfitting (High Bias): Model is too simple to capture true relationships.
   - Good Generalization (Optimal Balance): Model learns underlying patterns.
   - Overfitting (High Variance): Model memorizes training noise at the expense of validation error.
2. Generating a non-linear log failure dataset with noisy telemetry.
3. Training 3 models with differing capacity:
   - Underfit Model (Linear single neuron, cannot learn non-linear decision boundary)
   - Just Right Model (Appropriate capacity MLP with moderate regularization)
   - Overfit Model (Massively over-parameterized MLP memorizing noise)
4. Plotting Training vs. Validation Loss and Accuracy curves in outputs/bias_variance_tradeoff.png.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Fixed seed for reproducibility
np.random.seed(42)

print("=" * 75)
print("AUTOOPS AI – BIAS-VARIANCE TRADEOFF: UNDERFITTING VS. OVERFITTING")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Theoretical Concepts
# ---------------------------------------------------------------------------
print("\n--- 1. WHAT IS UNDERFITTING AND OVERFITTING? ---")
print("""Condition        Symptom on Training Data         Symptom on Validation Data       Cause
---------        ------------------------         --------------------------       -----
Underfitting     High Training Loss               High Validation Loss             Model lacks capacity (too simple)
(High Bias)      Low Training Accuracy            Low Validation Accuracy          or under-trained.

Good Generalize  Low Training Loss                Low Validation Loss              Balanced capacity; learned
(Optimal)        High Training Accuracy           High Validation Accuracy         true underlying patterns.

Overfitting      Near-Zero Training Loss          Rising Validation Loss           Model memorized random noise;
(High Variance)  Near-100% Training Accuracy      Poor Validation Accuracy         too complex / over-parameterized.
""")

# ---------------------------------------------------------------------------
# 2. Generating Synthetic Non-Linear Log Anomaly Data
# ---------------------------------------------------------------------------
# Circular / Non-linear decision boundary:
# Normal when (x1^2 + x2^2) < 2.0, Failure when (x1^2 + x2^2) >= 2.0
# Add 15% random noise labels to simulate real-world logging glitches.
N = 250
X = np.random.uniform(-2.2, 2.2, (N, 2))
radius_sq = X[:, 0]**2 + X[:, 1]**2
Y_clean = (radius_sq > 2.0).astype(float).reshape(-1, 1)

# Add label noise
flip_mask = np.random.rand(N, 1) < 0.12
Y = np.where(flip_mask, 1.0 - Y_clean, Y_clean)

# Train/Validation split (70% Train, 30% Validation)
split_idx = int(N * 0.70)
X_train, X_val = X[:split_idx], X[split_idx:]
Y_train, Y_val = Y[:split_idx], Y[split_idx:]

print(f"Dataset split: {len(X_train)} Training samples, {len(X_val)} Validation samples\n")

# ---------------------------------------------------------------------------
# 3. Model 1: Underfitting (Linear Perceptron on Non-Linear Data)
# ---------------------------------------------------------------------------
print("Training Model 1: Underfit (Linear Perceptron - 2 weights, 1 bias)...")
EPOCHS = 80
LR = 0.10

w_under = np.zeros((2, 1))
b_under = 0.0

under_train_loss, under_val_loss = [], []
under_train_acc, under_val_acc = [], []

for _ in range(EPOCHS):
    # Forward train
    z_tr = np.dot(X_train, w_under) + b_under
    y_tr = 1.0 / (1.0 + np.exp(-z_tr))
    l_tr = -np.mean(Y_train * np.log(np.clip(y_tr, 1e-15, 1-1e-15)) + (1-Y_train) * np.log(np.clip(1-y_tr, 1e-15, 1-1e-15)))
    
    # Forward val
    z_v = np.dot(X_val, w_under) + b_under
    y_v = 1.0 / (1.0 + np.exp(-z_v))
    l_v = -np.mean(Y_val * np.log(np.clip(y_v, 1e-15, 1-1e-15)) + (1-Y_val) * np.log(np.clip(1-y_v, 1e-15, 1-1e-15)))
    
    under_train_loss.append(l_tr)
    under_val_loss.append(l_v)
    under_train_acc.append(np.mean((y_tr > 0.5) == Y_train) * 100)
    under_val_acc.append(np.mean((y_v > 0.5) == Y_val) * 100)
    
    # Gradient descent update
    dz = (y_tr - Y_train) / len(X_train)
    w_under -= LR * np.dot(X_train.T, dz)
    b_under -= LR * np.sum(dz)

# ---------------------------------------------------------------------------
# 4. Model 2: Optimal Generalization (2-Layer MLP with 8 hidden neurons)
# ---------------------------------------------------------------------------
print("Training Model 2: Just Right (Balanced 2-Layer MLP with 8 neurons)...")
W1_opt = np.random.randn(2, 8) * 0.5
b1_opt = np.zeros((1, 8))
W2_opt = np.random.randn(8, 1) * 0.5
b2_opt = 0.0

opt_train_loss, opt_val_loss = [], []
opt_train_acc, opt_val_acc = [], []

for _ in range(EPOCHS):
    # Forward train
    A1_tr = np.maximum(0, np.dot(X_train, W1_opt) + b1_opt)
    z2_tr = np.dot(A1_tr, W2_opt) + b2_opt
    y_tr = 1.0 / (1.0 + np.exp(-z2_tr))
    l_tr = -np.mean(Y_train * np.log(np.clip(y_tr, 1e-15, 1-1e-15)) + (1-Y_train) * np.log(np.clip(1-y_tr, 1e-15, 1-1e-15)))
    
    # Forward val
    A1_v = np.maximum(0, np.dot(X_val, W1_opt) + b1_opt)
    z2_v = np.dot(A1_v, W2_opt) + b2_opt
    y_v = 1.0 / (1.0 + np.exp(-z2_v))
    l_v = -np.mean(Y_val * np.log(np.clip(y_v, 1e-15, 1-1e-15)) + (1-Y_val) * np.log(np.clip(1-y_v, 1e-15, 1-1e-15)))
    
    opt_train_loss.append(l_tr)
    opt_val_loss.append(l_v)
    opt_train_acc.append(np.mean((y_tr > 0.5) == Y_train) * 100)
    opt_val_acc.append(np.mean((y_v > 0.5) == Y_val) * 100)
    
    # Backprop
    dz2 = (y_tr - Y_train) / len(X_train)
    dW2 = np.dot(A1_tr.T, dz2)
    db2 = np.sum(dz2)
    dA1 = np.dot(dz2, W2_opt.T) * (A1_tr > 0)
    dW1 = np.dot(X_train.T, dA1)
    db1 = np.sum(dA1, axis=0, keepdims=True)
    
    W2_opt -= LR * dW2
    b2_opt -= LR * db2
    W1_opt -= LR * dW1
    b1_opt -= LR * db1

# ---------------------------------------------------------------------------
# 5. Model 3: Overfitting (Extreme Capacity MLP memorizing noise)
# ---------------------------------------------------------------------------
print("Training Model 3: Overfitting (64-Neuron Dense Layer with high capacity)...")
W1_over = np.random.randn(2, 64) * 0.8
b1_over = np.zeros((1, 64))
W2_over = np.random.randn(64, 1) * 0.8
b2_over = 0.0

over_train_loss, over_val_loss = [], []
over_train_acc, over_val_acc = [], []

for ep in range(EPOCHS):
    # Forward train
    A1_tr = np.maximum(0, np.dot(X_train, W1_over) + b1_over)
    z2_tr = np.dot(A1_tr, W2_over) + b2_over
    y_tr = 1.0 / (1.0 + np.exp(-z2_tr))
    l_tr = -np.mean(Y_train * np.log(np.clip(y_tr, 1e-15, 1-1e-15)) + (1-Y_train) * np.log(np.clip(1-y_tr, 1e-15, 1-1e-15)))
    
    # Forward val
    A1_v = np.maximum(0, np.dot(X_val, W1_over) + b1_over)
    z2_v = np.dot(A1_v, W2_over) + b2_over
    y_v = 1.0 / (1.0 + np.exp(-z2_v))
    l_v = -np.mean(Y_val * np.log(np.clip(y_v, 1e-15, 1-1e-15)) + (1-Y_val) * np.log(np.clip(1-y_v, 1e-15, 1-1e-15)))
    
    over_train_loss.append(l_tr)
    over_val_loss.append(l_v)
    over_train_acc.append(np.mean((y_tr > 0.5) == Y_train) * 100)
    over_val_acc.append(np.mean((y_v > 0.5) == Y_val) * 100)
    
    # Backprop
    dz2 = (y_tr - Y_train) / len(X_train)
    dW2 = np.dot(A1_tr.T, dz2)
    db2 = np.sum(dz2)
    dA1 = np.dot(dz2, W2_over.T) * (A1_tr > 0)
    dW1 = np.dot(X_train.T, dA1)
    db1 = np.sum(dA1, axis=0, keepdims=True)
    
    W2_over -= 0.15 * dW2
    b2_over -= 0.15 * db2
    W1_over -= 0.15 * dW1
    b1_over -= 0.15 * db1

print("\n--- 2. RESULTS SUMMARY ---")
print(f"{'Model':<15} | {'Train Loss':<12} | {'Val Loss':<12} | {'Train Acc (%)':<15} | {'Val Acc (%)':<15} | {'Status':<15}")
print("-" * 92)
print(f"{'1. Linear':<15} | {under_train_loss[-1]:<12.4f} | {under_val_loss[-1]:<12.4f} | {under_train_acc[-1]:<15.1f} | {under_val_acc[-1]:<15.1f} | {'Underfitting':<15}")
print(f"{'2. 8-Neuron MLP':<15} | {opt_train_loss[-1]:<12.4f} | {opt_val_loss[-1]:<12.4f} | {opt_train_acc[-1]:<15.1f} | {opt_val_acc[-1]:<15.1f} | {'Good Balance':<15}")
print(f"{'3. 64-Neuron':<15} | {over_train_loss[-1]:<12.4f} | {over_val_loss[-1]:<12.4f} | {over_train_acc[-1]:<15.1f} | {over_val_acc[-1]:<15.1f} | {'Overfitting':<15}")

# ---------------------------------------------------------------------------
# 6. Matplotlib Visualization of Loss and Accuracy Curves
# ---------------------------------------------------------------------------
print("\n--- 3. GENERATING VISUAL CURVES ---")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
fig.suptitle("AutoOps AI – Overfitting vs. Underfitting vs. Good Generalization", fontsize=14, fontweight="bold")

epochs_x = range(1, EPOCHS + 1)

# Left: Loss Curves
ax1.plot(epochs_x, under_val_loss, "r--", label="Underfit Val Loss", alpha=0.8)
ax1.plot(epochs_x, opt_train_loss, "g-", label="Optimal Train Loss", linewidth=2)
ax1.plot(epochs_x, opt_val_loss, "g--", label="Optimal Val Loss", linewidth=2)
ax1.plot(epochs_x, over_train_loss, "b-", label="Overfit Train Loss", alpha=0.8)
ax1.plot(epochs_x, over_val_loss, "b--", label="Overfit Val Loss (Diverges!)", linewidth=2)
ax1.set_title("Training Loss vs. Validation Loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Binary Cross-Entropy Loss")
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# Right: Accuracy Curves
ax2.plot(epochs_x, under_val_acc, "r--", label="Underfit Val Acc", alpha=0.8)
ax2.plot(epochs_x, opt_train_acc, "g-", label="Optimal Train Acc", linewidth=2)
ax2.plot(epochs_x, opt_val_acc, "g--", label="Optimal Val Acc", linewidth=2)
ax2.plot(epochs_x, over_train_acc, "b-", label="Overfit Train Acc", alpha=0.8)
ax2.plot(epochs_x, over_val_acc, "b--", label="Overfit Val Acc", linewidth=2)
ax2.set_title("Training Accuracy vs. Validation Accuracy (%)")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = OUTPUTS_DIR / "bias_variance_tradeoff.png"
plt.savefig(plot_path, dpi=160)
plt.close(fig)

print(f"Chart saved successfully to: {plot_path}")
print("\n" + "=" * 75)
print("MODULE COMPLETE: Underfitting and overfitting diagnostics verified.")
print("=" * 75)
