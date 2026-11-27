"""gradient_descent.py - Batch, Stochastic, and Mini-Batch Gradient Descent.

AutoOps AI – Deep Learning: Neural Network Training

This script demonstrates:
1. What optimization means in neural networks (loss landscape minimization).
2. How gradients guide weight updates in the direction of steepest descent.
3. Three fundamental Gradient Descent variants:
   - Batch Gradient Descent (BGD)
   - Stochastic Gradient Descent (SGD)
   - Mini-Batch Gradient Descent (MBGD)
4. Comparative mathematical walkthrough and numerical parameter updates.
5. Tracking convergence trajectories and trade-offs (speed, noise, memory).
"""

import numpy as np

# Set fixed random seed for reproducible demonstrations
np.random.seed(42)

print("=" * 75)
print("AUTOOPS AI – NEURAL NETWORK TRAINING: GRADIENT DESCENT VARIANTS")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. What Optimization Means in Neural Networks
# ---------------------------------------------------------------------------
print("\n--- 1. WHAT IS OPTIMIZATION? ---")
print("""Optimization is the mathematical process of adjusting a network's trainable
parameters (weights W and biases b) to minimize a scalar Loss Function L(W, b).

The gradient ∇L represents a vector of partial derivatives pointing in the
direction of the STEEPEST ASCENT (fastest increase in error):
  ∇_θ L = [ ∂L/∂θ_1, ∂L/∂θ_2, ..., ∂L/∂θ_d ]

Gradient Descent moves parameters in the exact OPPOSITE direction of the gradient
scaled by a step size known as the Learning Rate (α):
  θ_{t+1} = θ_t - α * ∇_θ L(θ_t)
""")

# ---------------------------------------------------------------------------
# 2. Generating a Realistic Log Feature Dataset
# ---------------------------------------------------------------------------
# Let's generate N = 120 synthetic log telemetry records:
# Features:
#   x1: Error keyword density (0.0 to 5.0)
#   x2: Average query latency in seconds (0.1 to 10.0)
# Target (y):
#   Continuous incident severity score: y = 1.5 * x1 + 0.8 * x2 + 2.0 + noise
N = 120
X1 = np.random.uniform(0.0, 5.0, (N, 1))
X2 = np.random.uniform(0.1, 10.0, (N, 1))
noise = np.random.normal(0.0, 0.5, (N, 1))
y_true = 1.5 * X1 + 0.8 * X2 + 2.0 + noise

# Design matrix with bias column: X has shape (120, 3) where column 0 is bias 1.0
X = np.hstack([np.ones((N, 1)), X1, X2])
# True parameter vector: [bias=2.0, w1=1.5, w2=0.8]
true_theta = np.array([[2.0], [1.5], [0.8]])

print("--- 2. DATASET SUMMARY ---")
print(f"Total samples (N): {N}")
print(f"Features: [Bias=1.0, Error_Density, Query_Latency]")
print(f"True target parameters to discover: Bias={true_theta[0,0]:.2f}, w1={true_theta[1,0]:.2f}, w2={true_theta[2,0]:.2f}\n")

# Mean Squared Error Loss helper
def compute_loss(X_data, y_data, theta):
    N_samples = X_data.shape[0]
    errors = np.dot(X_data, theta) - y_data
    return (1.0 / (2.0 * N_samples)) * np.sum(errors ** 2)

# Gradient helper for Mean Squared Error: ∇L = (1/N) * X^T * (X * theta - y)
def compute_gradient(X_data, y_data, theta):
    N_samples = X_data.shape[0]
    errors = np.dot(X_data, theta) - y_data
    return (1.0 / N_samples) * np.dot(X_data.T, errors)

# Initial parameters (starting far from optimum)
theta_init = np.array([[0.0], [0.0], [0.0]])
alpha = 0.02
epochs = 50

# ---------------------------------------------------------------------------
# 3. Variant 1: Batch Gradient Descent (BGD)
# ---------------------------------------------------------------------------
# Uses ALL N samples in every single update step.
# Update frequency: 1 update per epoch.
print("--- 3. BATCH GRADIENT DESCENT (BGD) ---")
theta_bgd = theta_init.copy()
bgd_losses = []

for epoch in range(epochs):
    loss = compute_loss(X, y_true, theta_bgd)
    bgd_losses.append(loss)
    grad = compute_gradient(X, y_true, theta_bgd)
    theta_bgd -= alpha * grad

print(f"BGD Final Parameters after {epochs} epochs:")
print(f"  Bias={theta_bgd[0,0]:.4f}, w1={theta_bgd[1,0]:.4f}, w2={theta_bgd[2,0]:.4f}")
print(f"  Final Loss: {bgd_losses[-1]:.4f} (Updates made: {epochs})")
print("  Characteristics: Smooth, deterministic trajectory; computationally slow on large N.\n")

# ---------------------------------------------------------------------------
# 4. Variant 2: Stochastic Gradient Descent (SGD)
# ---------------------------------------------------------------------------
# Updates parameters on EACH individual sample (batch_size = 1).
# Update frequency: N updates per epoch (120 updates per epoch).
print("--- 4. STOCHASTIC GRADIENT DESCENT (SGD) ---")
theta_sgd = theta_init.copy()
sgd_losses = []
sgd_step_alpha = 0.005  # Lower learning rate needed due to high variance

for epoch in range(epochs):
    # Shuffle dataset each epoch
    indices = np.random.permutation(N)
    X_shuffled = X[indices]
    y_shuffled = y_true[indices]
    
    for i in range(N):
        x_i = X_shuffled[i:i+1]
        y_i = y_shuffled[i:i+1]
        grad_i = compute_gradient(x_i, y_i, theta_sgd)
        theta_sgd -= sgd_step_alpha * grad_i
        
    epoch_loss = compute_loss(X, y_true, theta_sgd)
    sgd_losses.append(epoch_loss)

print(f"SGD Final Parameters after {epochs} epochs:")
print(f"  Bias={theta_sgd[0,0]:.4f}, w1={theta_sgd[1,0]:.4f}, w2={theta_sgd[2,0]:.4f}")
print(f"  Final Loss: {sgd_losses[-1]:.4f} (Updates made: {epochs * N})")
print("  Characteristics: Highly stochastic and noisy trajectory; escapes local minima; poor vectorization.\n")

# ---------------------------------------------------------------------------
# 5. Variant 3: Mini-Batch Gradient Descent (MBGD)
# ---------------------------------------------------------------------------
# Compromise: Updates parameters on small subsets (e.g., batch_size = 16 or 32).
# Update frequency: ceil(N / batch_size) updates per epoch.
print("--- 5. MINI-BATCH GRADIENT DESCENT (MBGD) ---")
theta_mbgd = theta_init.copy()
mbgd_losses = []
batch_size = 16
num_batches = int(np.ceil(N / batch_size))

for epoch in range(epochs):
    indices = np.random.permutation(N)
    X_shuffled = X[indices]
    y_shuffled = y_true[indices]
    
    for b in range(num_batches):
        start_idx = b * batch_size
        end_idx = min(start_idx + batch_size, N)
        X_batch = X_shuffled[start_idx:end_idx]
        y_batch = y_shuffled[start_idx:end_idx]
        
        grad_batch = compute_gradient(X_batch, y_batch, theta_mbgd)
        theta_mbgd -= alpha * grad_batch
        
    epoch_loss = compute_loss(X, y_true, theta_mbgd)
    mbgd_losses.append(epoch_loss)

print(f"MBGD Final Parameters after {epochs} epochs (Batch Size={batch_size}):")
print(f"  Bias={theta_mbgd[0,0]:.4f}, w1={theta_mbgd[1,0]:.4f}, w2={theta_mbgd[2,0]:.4f}")
print(f"  Final Loss: {mbgd_losses[-1]:.4f} (Updates made: {epochs * num_batches})")
print("  Characteristics: Industry standard; combines vectorization speed with regularizing gradient noise.\n")

# ---------------------------------------------------------------------------
# 6. Comparative Summary Table
# ---------------------------------------------------------------------------
print("=" * 75)
print("6. COMPARISON OF GRADIENT DESCENT VARIANTS")
print("=" * 75)
print(f"{'Method':<20} | {'Batch Size':<12} | {'Updates/Epoch':<15} | {'Trajectory':<15} | {'Hardware Efficiency':<20}")
print("-" * 90)
print(f"{'Batch (BGD)':<20} | {'N (All)':<12} | {'1':<15} | {'Smooth/Straight':<15} | {'High memory on large N':<20}")
print(f"{'Stochastic (SGD)':<20} | {'1':<12} | {f'{N}':<15} | {'Erratic/Noisy':<15} | {'Poor (no matrix math)':<20}")
print(f"{'Mini-Batch (MBGD)':<20} | {f'{batch_size}':<12} | {f'{num_batches}':<15} | {'Moderate/Stable':<15} | {'Optimal (GPU/SIMD ready)':<20}")
print("=" * 75)
