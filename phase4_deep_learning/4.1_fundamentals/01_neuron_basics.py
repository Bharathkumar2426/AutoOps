"""01_neuron_basics.py - Fundamentals of Artificial Neurons.

AutoOps AI – Phase 4.1: Deep Learning Fundamentals

This script demonstrates:
1. Biological vs. Artificial Neuron analogies.
2. The core mathematical structure of a single artificial neuron:
   Inputs (x), Weights (w), Bias (b), and the Weighted Sum (z).
3. Step-by-step manual calculation vs. NumPy vectorized dot product.
4. The role of the Bias term (shifting the activation threshold).
5. Extending from a single neuron to a layer of multiple neurons (matrix math).
"""

import numpy as np

# Set fixed random seed for reproducible demonstrations
np.random.seed(42)

print("=" * 70)
print("AUTOOPS AI – PHASE 4.1: DEEP LEARNING FUNDAMENTALS")
print("MODULE 01: ARTIFICIAL NEURON BASICS")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Biological Inspiration vs. Artificial Neuron
# ---------------------------------------------------------------------------
print("\n--- 1. BIOLOGICAL VS. ARTIFICIAL NEURON ---")
print("""Biological Component  -> Artificial Counterpart -> Purpose
--------------------     ----------------------    -----------------------------------
Dendrites             -> Inputs (x_1, x_2, ...)  -> Receive input signals (features)
Synapses              -> Weights (w_1, w_2, ...) -> Scale importance/strength of input
Soma (Cell Body)      -> Summation & Bias (+ b)  -> Aggregate signals into weighted sum z
Axon / Action Pot.    -> Activation Function f(z)-> Fire non-linear output signal to next layer
""")

# ---------------------------------------------------------------------------
# 2. Single Neuron Mathematical Structure
# ---------------------------------------------------------------------------
# Formula:
#   z = (w1 * x1) + (w2 * x2) + ... + (wn * xn) + b
# In vector notation:
#   z = w^T · x + b = dot(w, x) + b
print("--- 2. SINGLE NEURON COMPUTATION (LOG FEATURE SCORING) ---")

# Suppose an AutoOps agent analyzes a log line and extracts 3 numerical features:
# Feature 1 (x1): Normalized count of error keywords (e.g. 'failed', 'timeout')
# Feature 2 (x2): Normalized execution latency (in seconds)
# Feature 3 (x3): Normalized memory consumption ratio (0.0 to 1.0)
inputs = np.array([2.0, 4.5, 0.85])  # Shape: (3,)

# Weights represent the learned importance of each feature in predicting an outage:
weights = np.array([0.75, 0.40, 1.20])  # Shape: (3,)

# Bias allows the neuron to shift its baseline threshold up or down
bias = -2.50

print(f"Input features (x) : {inputs}")
print(f"Synaptic weights(w): {weights}")
print(f"Neuron bias (b)    : {bias:.2f}")

# Manual step-by-step calculation
product_1 = inputs[0] * weights[0]
product_2 = inputs[1] * weights[1]
product_3 = inputs[2] * weights[2]
weighted_sum_manual = product_1 + product_2 + product_3 + bias

print("\nManual Calculation:")
print(f"  ({inputs[0]} * {weights[0]}) + ({inputs[1]} * {weights[1]}) + ({inputs[2]} * {weights[2]}) + ({bias})")
print(f"  = {product_1:.3f} + {product_2:.3f} + {product_3:.3f} + ({bias:.3f})")
print(f"  = {weighted_sum_manual:.4f}")

# Vectorized computation using NumPy dot product: dot(w, x) + b
weighted_sum_vectorized = np.dot(inputs, weights) + bias
print(f"\nNumPy Vectorized Calculation (np.dot(x, w) + b): {weighted_sum_vectorized:.4f}")
assert np.isclose(weighted_sum_manual, weighted_sum_vectorized), "Calculations must match!"

# ---------------------------------------------------------------------------
# 3. Why Bias is Essential
# ---------------------------------------------------------------------------
print("\n--- 3. THE ROLE OF BIAS ---")
print("Without bias (b = 0), if all input features are zero (x = [0, 0, 0]):")
print(f"  z = dot([0, 0, 0], w) = {np.dot(np.zeros(3), weights)}")
print("A neuron without bias is constrained to pass through the origin.")
print(f"With bias (b = {bias}):")
print(f"  z = dot([0, 0, 0], w) + ({bias}) = {bias}")
print("Bias acts as an internal activation threshold independent of inputs.")

# ---------------------------------------------------------------------------
# 4. From a Single Neuron to a Layer of Neurons
# ---------------------------------------------------------------------------
# In a real neural network, a layer contains multiple neurons operating in parallel.
# Suppose Layer 1 has 4 neurons, each receiving the same 3 log input features:
print("\n--- 4. MULTI-NEURON DENSE LAYER ---")

num_inputs = 3
num_neurons = 4

# Weight matrix: Shape is (num_inputs, num_neurons) -> (3, 4)
# Column j represents the weights for neuron j
W_layer = np.array([
    [ 0.75, -0.20,  0.50,  0.10],   # Weights for input x1 across 4 neurons
    [ 0.40,  0.80, -0.60,  0.35],   # Weights for input x2 across 4 neurons
    [ 1.20, -0.50,  0.90, -0.45]    # Weights for input x3 across 4 neurons
])

# Bias vector: One bias per neuron -> Shape: (4,)
b_layer = np.array([-2.50, 0.10, -0.80, 0.25])

# Matrix multiplication: Z = X · W + b
# Shape: (3,) · (3, 4) + (4,) -> (4,)
z_layer = np.dot(inputs, W_layer) + b_layer

print(f"Input vector shape   : {inputs.shape} -> {inputs}")
print(f"Weight matrix shape  : {W_layer.shape} ->\n{W_layer}")
print(f"Bias vector shape    : {b_layer.shape} -> {b_layer}")
print(f"\nResulting Layer Pre-activation Output (z):")
for i, val in enumerate(z_layer, start=1):
    print(f"  Neuron {i}: z_{i} = {val:.4f}")

# ---------------------------------------------------------------------------
# 5. Batch Processing (Multiple Log Samples Simultaneously)
# ---------------------------------------------------------------------------
# In production, networks process batches of logs simultaneously for high throughput.
# Suppose we have a batch of 2 log records:
print("\n--- 5. BATCH INFERENCE (MATRIX MATH) ---")

batch_inputs = np.array([
    [2.0, 4.5, 0.85],   # Sample 1: High error count, slow latency, high RAM
    [0.0, 0.1, 0.20]    # Sample 2: Healthy routine heartbeat log
])  # Shape: (2, 3)

# Batch Z = X_batch · W + b
# Shape: (2, 3) · (3, 4) + (4,) -> (2, 4)
batch_z = np.dot(batch_inputs, W_layer) + b_layer

print(f"Batch inputs shape: {batch_inputs.shape} (2 log entries, 3 features each)")
print(f"Batch output shape: {batch_z.shape} (2 log entries, 4 neuron outputs each)")
print("\nBatch Output Matrix (Z):")
print(batch_z.round(4))

print("\n" + "=" * 70)
print("MODULE 01 COMPLETE: Fundamental neuron mathematics successfully verified.")
print("=" * 70)
