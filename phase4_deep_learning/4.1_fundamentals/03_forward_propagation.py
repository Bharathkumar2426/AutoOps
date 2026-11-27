r"""03_forward_propagation.py - Data Flow through Multi-Layer Neural Networks.

AutoOps AI – Phase 4.1: Deep Learning Fundamentals

This script demonstrates:
1. The concept and mathematics of Forward Propagation.
2. Architecture of a Multi-Layer Perceptron (MLP):
   - Input Layer (d = 3 features)
   - Hidden Layer 1 (4 neurons, ReLU)
   - Hidden Layer 2 (4 neurons, ReLU)
   - Output Layer (3 neurons, Softmax for INFO, WARNING, ERROR)
3. Step-by-step matrix transformations ($X \rightarrow Z^{[1]} \rightarrow A^{[1]} \rightarrow Z^{[2]} \rightarrow A^{[2]} \rightarrow Z^{[3]} \rightarrow \hat{Y}$).
4. Single-sample inference vs. vectorized batch inference.
5. Extracting final class predictions via argmax.
"""

import numpy as np

# Set fixed random seed for reproducible weights
np.random.seed(42)

print("=" * 70)
print("AUTOOPS AI – PHASE 4.1: DEEP LEARNING FUNDAMENTALS")
print("MODULE 03: FORWARD PROPAGATION")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Activation Helpers
# ---------------------------------------------------------------------------
def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)

def softmax(z: np.ndarray) -> np.ndarray:
    exp_shifted = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return exp_shifted / np.sum(exp_shifted, axis=-1, keepdims=True)

# ---------------------------------------------------------------------------
# 2. Network Architecture Definition
# ---------------------------------------------------------------------------
# Network Dimensions:
# Input Layer (L0)  : 3 features [error_keyword_ratio, latency_sec, retry_count]
# Hidden Layer 1 (L1): 4 neurons (ReLU)
# Hidden Layer 2 (L2): 4 neurons (ReLU)
# Output Layer (L3)  : 3 neurons (Softmax: INFO, WARNING, ERROR)

CLASSES = ["INFO", "WARNING", "ERROR"]

# Initialize weights with small random values (standard He/Xavier-style scale)
W1 = np.random.randn(3, 4) * 0.5
b1 = np.zeros(4)

W2 = np.random.randn(4, 4) * 0.5
b2 = np.zeros(4)

W3 = np.random.randn(4, 3) * 0.5
b3 = np.zeros(3)

print("\n--- 1. NETWORK ARCHITECTURE & PARAMETERS ---")
print(f"Layer 1 Weights W1 shape: {W1.shape}, Bias b1 shape: {b1.shape}")
print(f"Layer 2 Weights W2 shape: {W2.shape}, Bias b2 shape: {b2.shape}")
print(f"Layer 3 Weights W3 shape: {W3.shape}, Bias b3 shape: {b3.shape}")
total_params = W1.size + b1.size + W2.size + b2.size + W3.size + b3.size
print(f"Total Trainable Parameters: {total_params} parameters")

# ---------------------------------------------------------------------------
# 3. Single Sample Forward Propagation (Step-by-Step)
# ---------------------------------------------------------------------------
print("\n--- 2. STEP-BY-STEP FORWARD PASS (SINGLE LOG SAMPLE) ---")

# Suppose a log message arrives with:
# x1: 3.2 (high error terms), x2: 4.8 (high latency), x3: 2.0 (multiple retries)
x_sample = np.array([3.2, 4.8, 2.0])  # Shape: (3,)
print(f"Input Feature Vector x: {x_sample}")

# --- Layer 1 Computation ---
# Linear: Z^[1] = x · W1 + b1
# Activation: A^[1] = ReLU(Z^[1])
z1 = np.dot(x_sample, W1) + b1
a1 = relu(z1)
print(f"\n[Layer 1 - Hidden]")
print(f"  Pre-activation  z1: {np.round(z1, 4)}")
print(f"  Post-activation a1: {np.round(a1, 4)}  (Values <= 0 clipped by ReLU)")

# --- Layer 2 Computation ---
# Linear: Z^[2] = a1 · W2 + b2
# Activation: A^[2] = ReLU(Z^[2])
z2 = np.dot(a1, W2) + b2
a2 = relu(z2)
print(f"\n[Layer 2 - Hidden]")
print(f"  Pre-activation  z2: {np.round(z2, 4)}")
print(f"  Post-activation a2: {np.round(a2, 4)}")

# --- Layer 3 Computation (Output) ---
# Linear: Z^[3] = a2 · W3 + b3
# Activation: y_hat = Softmax(Z^[3])
z3 = np.dot(a2, W3) + b3
y_hat = softmax(z3)
print(f"\n[Layer 3 - Output]")
print(f"  Logits          z3: {np.round(z3, 4)}")
print(f"  Probabilities y_hat:{np.round(y_hat, 4)}")

predicted_class_idx = np.argmax(y_hat)
predicted_class = CLASSES[predicted_class_idx]
print(f"\nFinal Predicted Class: [{predicted_class}] with {y_hat[predicted_class_idx]*100:.2f}% confidence.")

# ---------------------------------------------------------------------------
# 4. Vectorized Batch Forward Propagation
# ---------------------------------------------------------------------------
print("\n--- 3. BATCH FORWARD PROPAGATION (3 SAMPLES SIMULTANEOUSLY) ---")

# Batch matrix X: Shape (N, d) = (3, 3)
# Row 0: Severe incident log (high errors, high latency)
# Row 1: Mild warning log (moderate latency, zero errors)
# Row 2: Routine healthy heartbeat log
X_batch = np.array([
    [3.2, 4.8, 2.0],  # Outage-like log
    [0.1, 2.5, 1.0],  # Latency warning-like log
    [0.0, 0.2, 0.0]   # Healthy info-like log
])

# Complete vectorized forward pass:
# Step 1
Z1_batch = np.dot(X_batch, W1) + b1
A1_batch = relu(Z1_batch)

# Step 2
Z2_batch = np.dot(A1_batch, W2) + b2
A2_batch = relu(Z2_batch)

# Step 3
Z3_batch = np.dot(A2_batch, W3) + b3
Y_hat_batch = softmax(Z3_batch)

print(f"Batch Input Shape : {X_batch.shape} -> 3 samples, 3 features")
print(f"Batch Output Shape: {Y_hat_batch.shape} -> 3 samples, 3 class probabilities\n")

print("Batch Classification Predictions:")
for i in range(len(X_batch)):
    probs = Y_hat_batch[i]
    best_idx = np.argmax(probs)
    best_cls = CLASSES[best_idx]
    conf = probs[best_idx] * 100
    prob_str = ", ".join([f"{c}: {p*100:4.1f}%" for c, p in zip(CLASSES, probs)])
    print(f"  Sample {i+1} [x={X_batch[i]}]: Predicted [{best_cls:<7}] ({conf:4.1f}%) | Probabilities: [{prob_str}]")

print("\n" + "=" * 70)
print("MODULE 03 COMPLETE: Multi-layer forward propagation math verified.")
print("=" * 70)
