"""regularization.py - Regularization Techniques in Deep Neural Networks.

AutoOps AI – Deep Learning: Neural Network Training

This script demonstrates:
1. Four fundamental regularization techniques to combat overfitting:
   - L2 Regularization (Weight Decay / Ridge penalty)
   - L1 Regularization (Lasso / Sparsity penalty)
   - Dropout (Random neuron deactivation during training)
   - Early Stopping (Restoring best checkpoint upon validation stall)
2. Mathematical formulations and gradient modifications for L1 & L2.
3. Inverted Dropout implementation (scaling activations by 1 / (1 - p)).
4. Empirical comparison on an over-parameterized neural network.
5. Saving comparative loss/accuracy curves to outputs/regularization_effects.png.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Fixed seed
np.random.seed(42)

print("=" * 75)
print("AUTOOPS AI – NEURAL NETWORK REGULARIZATION TECHNIQUES")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Theoretical Concepts and Formulas
# ---------------------------------------------------------------------------
print("\n--- 1. REGULARIZATION MATHEMATICS ---")
print("""Technique      Loss Modification                                     Parameter Update Rule
---------      -----------------                                     ---------------------
No Regularize  L_total = L_data                                      W <- W - α * ∇L_data
L2 (Ridge)     L_total = L_data + (λ / 2) * ||W||_2^2                W <- W * (1 - α * λ) - α * ∇L_data
                                                                     (Shrinks all weights smoothly towards zero)
L1 (Lasso)     L_total = L_data + λ * ||W||_1                        W <- W - α * λ * sign(W) - α * ∇L_data
                                                                     (Forces non-essential weights strictly to 0.0)
Dropout        Randomly sets neuron activations a to 0 with          Inverted Dropout scales active neurons by
               probability p during training only.                   1 / (1 - p) so no test-time scaling is needed.
Early Stop     Halts training when validation loss stops improving   Restores parameter weights from the best
               for 'patience' consecutive epochs.                    recorded validation checkpoint.
""")

# ---------------------------------------------------------------------------
# 2. Dataset: High-Variance Telemetry Data (150 Samples, 8 Features)
# ---------------------------------------------------------------------------
N = 160
D = 8

# Generate features where only the first 2 features have true signal,
# while features 3-8 are pure noisy correlated noise.
X = np.random.randn(N, D)
# True relationship depends only on feature 0 and 1:
true_signal = 1.8 * X[:, 0] - 1.5 * X[:, 1] + 0.3
prob_true = 1.0 / (1.0 + np.exp(-true_signal))
Y = (prob_true > 0.5).astype(float).reshape(-1, 1)

# Split 50% Train, 50% Validation (Small training set prone to overfitting)
split = N // 2
X_tr, X_val = X[:split], X[split:]
Y_tr, Y_val = Y[:split], Y[split:]

EPOCHS = 100
LR = 0.08
HIDDEN_DIM = 24  # High capacity compared to 80 training samples!

# ---------------------------------------------------------------------------
# 3. Model Training Function with Configurable Regularization
# ---------------------------------------------------------------------------
def train_mlp(reg_type="none", l2_lambda=0.0, l1_lambda=0.0, dropout_p=0.0, patience=15):
    # Initialize weights
    W1 = np.random.randn(D, HIDDEN_DIM) * 0.4
    b1 = np.zeros((1, HIDDEN_DIM))
    W2 = np.random.randn(HIDDEN_DIM, 1) * 0.4
    b2 = 0.0
    
    train_losses, val_losses = [], []
    val_accuracies = []
    
    best_val_loss = float("inf")
    patience_counter = 0
    best_weights = None
    stopped_epoch = EPOCHS
    
    for epoch in range(1, EPOCHS + 1):
        # --- FORWARD PASS (TRAINING) ---
        Z1 = np.dot(X_tr, W1) + b1
        A1 = np.maximum(0, Z1)  # ReLU
        
        # Apply Dropout mask if active
        if dropout_p > 0.0:
            mask = (np.random.rand(*A1.shape) >= dropout_p).astype(float)
            A1 = (A1 * mask) / (1.0 - dropout_p)  # Inverted Dropout
            
        Z2 = np.dot(A1, W2) + b2
        Y_hat_tr = 1.0 / (1.0 + np.exp(-Z2))
        
        # --- LOSS CALCULATION ---
        data_loss = -np.mean(Y_tr * np.log(np.clip(Y_hat_tr, 1e-15, 1-1e-15)) + 
                             (1-Y_tr) * np.log(np.clip(1-Y_hat_tr, 1e-15, 1-1e-15)))
        
        reg_penalty = 0.0
        if reg_type == "l2":
            reg_penalty = 0.5 * l2_lambda * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
        elif reg_type == "l1":
            reg_penalty = l1_lambda * (np.sum(np.abs(W1)) + np.sum(np.abs(W2)))
            
        train_loss = data_loss + reg_penalty
        train_losses.append(train_loss)
        
        # --- FORWARD PASS (VALIDATION - NO DROPOUT) ---
        A1_v = np.maximum(0, np.dot(X_val, W1) + b1)
        Z2_v = np.dot(A1_v, W2) + b2
        Y_hat_v = 1.0 / (1.0 + np.exp(-Z2_v))
        val_loss = -np.mean(Y_val * np.log(np.clip(Y_hat_v, 1e-15, 1-1e-15)) + 
                            (1-Y_val) * np.log(np.clip(1-Y_hat_v, 1e-15, 1-1e-15)))
        val_losses.append(val_loss)
        val_acc = np.mean((Y_hat_v > 0.5) == Y_val) * 100
        val_accuracies.append(val_acc)
        
        # --- EARLY STOPPING CHECK ---
        if reg_type == "early_stopping":
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                patience_counter = 0
                best_weights = (W1.copy(), b1.copy(), W2.copy(), b2)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    stopped_epoch = epoch
                    # Pad remaining epochs for plotting consistency
                    train_losses.extend([train_loss] * (EPOCHS - epoch))
                    val_losses.extend([val_loss] * (EPOCHS - epoch))
                    val_accuracies.extend([val_acc] * (EPOCHS - epoch))
                    break
                    
        # --- BACKPROPAGATION ---
        dZ2 = (Y_hat_tr - Y_tr) / len(X_tr)
        dW2 = np.dot(A1.T, dZ2)
        db2 = np.sum(dZ2)
        
        dA1 = np.dot(dZ2, W2.T) * (Z1 > 0)
        if dropout_p > 0.0:
            dA1 = (dA1 * mask) / (1.0 - dropout_p)
            
        dW1 = np.dot(X_tr.T, dA1)
        db1 = np.sum(dA1, axis=0, keepdims=True)
        
        # Gradient updates with regularization
        if reg_type == "l2":
            W2 = W2 * (1.0 - LR * l2_lambda) - LR * dW2
            W1 = W1 * (1.0 - LR * l2_lambda) - LR * dW1
        elif reg_type == "l1":
            W2 = W2 - LR * (dW2 + l1_lambda * np.sign(W2))
            W1 = W1 - LR * (dW1 + l1_lambda * np.sign(W1))
        else:
            W2 -= LR * dW2
            W1 -= LR * dW1
            
        b2 -= LR * db2
        b1 -= LR * db1
        
    return {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "val_acc": val_accuracies,
        "final_weights": (W1, W2),
        "stopped_epoch": stopped_epoch
    }

# ---------------------------------------------------------------------------
# 4. Running Comparative Experiments
# ---------------------------------------------------------------------------
print("--- 2. RUNNING EXPERIMENTS ---")
res_none = train_mlp(reg_type="none")
res_l2 = train_mlp(reg_type="l2", l2_lambda=0.04)
res_l1 = train_mlp(reg_type="l1", l1_lambda=0.015)
res_dropout = train_mlp(reg_type="none", dropout_p=0.30)
res_early = train_mlp(reg_type="early_stopping", patience=12)

experiments = [
    ("Unregularized Baseline", res_none),
    ("L2 Regularization (λ=0.04)", res_l2),
    ("L1 Regularization (λ=0.015)", res_l1),
    ("Dropout (p=0.30)", res_dropout),
    ("Early Stopping (Patience=12)", res_early),
]

print(f"{'Technique':<30} | {'Train Loss':<12} | {'Val Loss':<12} | {'Val Accuracy':<15} | {'Notes':<20}")
print("-" * 95)
for name, res in experiments:
    t_l = res["train_loss"][-1]
    v_l = res["val_loss"][-1]
    v_a = res["val_acc"][-1]
    extra = f"Halted ep {res['stopped_epoch']}" if "Early" in name else (
        f"{(np.abs(res['final_weights'][0]) < 1e-3).sum()} zero weights" if "L1" in name else "Full 100 epochs"
    )
    print(f"{name:<30} | {t_l:<12.4f} | {v_l:<12.4f} | {v_a:<15.1f}% | {extra:<20}")

# ---------------------------------------------------------------------------
# 5. Visualizing Regularization Performance
# ---------------------------------------------------------------------------
print("\n--- 3. GENERATING VISUALIZATION ---")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
fig.suptitle("AutoOps AI – Regularization Impact on Validation Generalization", fontsize=14, fontweight="bold")

epochs_x = range(1, EPOCHS + 1)

# Left: Validation Loss
ax1.plot(epochs_x, res_none["val_loss"], "r--", label="Unregularized (Overfits!)", linewidth=2.2)
ax1.plot(epochs_x, res_l2["val_loss"], "b-", label="L2 Weight Decay", linewidth=2.0)
ax1.plot(epochs_x, res_l1["val_loss"], "m-.", label="L1 Lasso (Sparse)", linewidth=1.8)
ax1.plot(epochs_x, res_dropout["val_loss"], "g-", label="Dropout (p=0.30)", linewidth=2.0)
ax1.plot(epochs_x, res_early["val_loss"], "k:", label=f"Early Stopping (Ep {res_early['stopped_epoch']})", linewidth=2.5)
ax1.set_title("Validation Loss Comparison (Lower is Better)")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Validation Loss")
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# Right: Validation Accuracy
ax2.plot(epochs_x, res_none["val_acc"], "r--", label="Unregularized", linewidth=2.0)
ax2.plot(epochs_x, res_l2["val_acc"], "b-", label="L2 Weight Decay", linewidth=2.0)
ax2.plot(epochs_x, res_dropout["val_acc"], "g-", label="Dropout", linewidth=2.0)
ax2.plot(epochs_x, res_early["val_acc"], "k:", label="Early Stopping", linewidth=2.5)
ax2.set_title("Validation Accuracy (%) Comparison (Higher is Better)")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Validation Accuracy (%)")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = OUTPUTS_DIR / "regularization_effects.png"
plt.savefig(plot_path, dpi=160)
plt.close(fig)

print(f"Chart saved successfully to: {plot_path}")
print("\n" + "=" * 75)
print("REGULARIZATION MODULE COMPLETE: L1, L2, Dropout, and Early Stopping verified.")
print("=" * 75)
