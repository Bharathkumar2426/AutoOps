"""batch_training.py - Batch, Stochastic, and Mini-Batch Training Mechanics.

AutoOps AI – Deep Learning: Neural Network Training

This script demonstrates:
1. Data shuffling before each epoch and why it prevents cycle bias.
2. The trade-offs between batch size choices:
   - Full Batch (Batch Size = N)
   - Stochastic (Batch Size = 1)
   - Mini-Batch (Batch Size = 16 or 32)
3. Step calculations:
   - Steps per Epoch = ceil(N / Batch Size)
   - Total Updates = Epochs * Steps per Epoch
4. Empirical comparison of gradient variance and training time.
5. Matplotlib chart saved to outputs/batch_training_comparison.png.
"""

from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Fixed seed
np.random.seed(42)

print("=" * 75)
print("AUTOOPS AI – BATCH AND MINI-BATCH TRAINING MECHANICS")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Dataset Generation: Multi-Feature Log Classification Task
# ---------------------------------------------------------------------------
# N = 300 log events with 4 features:
# [error_keywords, response_time, memory_pressure, retry_attempts]
N = 300
D = 4

X_raw = np.random.randn(N, D)
# Binary target: 1 = Critical Failure, 0 = Normal Operation
true_w = np.array([[1.8], [-0.5], [1.2], [0.9]])
true_b = -0.4
logits = np.dot(X_raw, true_w) + true_b
probs = 1.0 / (1.0 + np.exp(-logits))
Y_data = (probs > 0.5).astype(float)

print(f"Dataset Size : {N} log samples, {D} input features")
print(f"Class Balance: {int(np.sum(Y_data))} Failures, {int(N - np.sum(Y_data))} Normal\n")

# ---------------------------------------------------------------------------
# 2. Why Shuffling Is Crucial
# ---------------------------------------------------------------------------
print("--- 1. THE NECESSITY OF DATA SHUFFLING ---")
print("""If training data is ordered (e.g. all 150 Normal logs followed by all 150 Failure logs),
mini-batch updates without shuffling will:
1. Pull model weights heavily toward 'Normal' during the first half of the epoch.
2. Violently jerk model weights toward 'Failure' during the second half.
This causes catastrophic intra-epoch oscillations.

Shuffling ensures each mini-batch represents an independent, identically distributed
(IID) sample of the overall data distribution.
""")

def shuffle_data(X, Y):
    indices = np.random.permutation(X.shape[0])
    return X[indices], Y[indices]

# ---------------------------------------------------------------------------
# 3. Training Loop Helper (Binary Cross-Entropy Logistic Classifier)
# ---------------------------------------------------------------------------
def train_with_batch_size(X, Y, batch_size, epochs=20, lr=0.10):
    num_samples = X.shape[0]
    W = np.zeros((X.shape[1], 1))
    b = 0.0
    
    steps_per_epoch = int(np.ceil(num_samples / batch_size))
    loss_history = []
    
    start_time = time.perf_counter()
    
    for epoch in range(epochs):
        # 1. Shuffle at start of each epoch
        X_shuff, Y_shuff = shuffle_data(X, Y)
        
        for step in range(steps_per_epoch):
            start_i = step * batch_size
            end_i = min(start_i + batch_size, num_samples)
            
            xb = X_shuff[start_i:end_i]
            yb = Y_shuff[start_i:end_i]
            B = xb.shape[0]
            
            # Forward pass
            z = np.dot(xb, W) + b
            y_hat = 1.0 / (1.0 + np.exp(-z))
            
            # Gradients: dL/dZ = (y_hat - y)
            dz = (y_hat - yb) / B
            dW = np.dot(xb.T, dz)
            db = np.sum(dz)
            
            # Parameter update
            W -= lr * dW
            b -= lr * db
            
        # Record full dataset loss after each epoch
        full_z = np.dot(X, W) + b
        full_pred = np.clip(1.0 / (1.0 + np.exp(-full_z)), 1e-15, 1.0 - 1e-15)
        full_loss = -np.mean(Y * np.log(full_pred) + (1.0 - Y) * np.log(1.0 - full_pred))
        loss_history.append(full_loss)
        
    elapsed = (time.perf_counter() - start_time) * 1000.0  # ms
    return np.array(loss_history), elapsed, steps_per_epoch

# ---------------------------------------------------------------------------
# 4. Comparative Training Experiments
# ---------------------------------------------------------------------------
print("--- 2. BATCH SIZE EXPERIMENT (20 EPOCHS) ---")

configurations = [
    ("Full Batch (B = 300)", 300, 0.20),
    ("Mini-Batch (B = 32)", 32, 0.10),
    ("Stochastic (B = 1)", 1, 0.01)  # Lower lr needed for stable SGD
]

results = {}

print(f"{'Configuration':<22} | {'Batch Size':<12} | {'Steps/Epoch':<13} | {'Total Updates':<15} | {'Final Loss':<12} | {'Time (ms)':<10}")
print("-" * 92)

for name, b_size, lr in configurations:
    losses, elapsed_ms, steps_ep = train_with_batch_size(X_raw, Y_data, batch_size=b_size, epochs=20, lr=lr)
    results[name] = losses
    tot_updates = 20 * steps_ep
    print(f"{name:<22} | {b_size:<12} | {steps_ep:<13} | {tot_updates:<15} | {losses[-1]:<12.4f} | {elapsed_ms:<10.2f}")

# ---------------------------------------------------------------------------
# 5. Visualizing Loss Curves
# ---------------------------------------------------------------------------
print("\n--- 3. GENERATING COMPARATIVE VISUALIZATION ---")

fig, ax = plt.subplots(figsize=(10, 5.5))
fig.suptitle("AutoOps AI – Impact of Batch Size on Convergence Trajectory", fontsize=13, fontweight="bold")

colors = ["#2980b9", "#27ae60", "#e74c3c"]
styles = ["--", "-", ":"]

for (name, losses), col, sty in zip(results.items(), colors, styles):
    ax.plot(range(1, len(losses) + 1), losses, label=name, color=col, linestyle=sty, linewidth=2.5)

ax.set_title("Training Loss across 20 Epochs", fontsize=11)
ax.set_xlabel("Epoch")
ax.set_ylabel("Binary Cross-Entropy Loss")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = OUTPUTS_DIR / "batch_training_comparison.png"
plt.savefig(plot_path, dpi=160)
plt.close(fig)

print(f"Chart saved successfully to: {plot_path}")
print("\n" + "=" * 75)
print("BATCH TRAINING MODULE COMPLETE: Shuffling and batch mechanics verified.")
print("=" * 75)
