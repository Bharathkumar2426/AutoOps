"""tensor_operations.py - Math, Matrix Multiplication, and Broadcasting in PyTorch.

AutoOps AI – Deep Learning: PyTorch Fundamentals

This script demonstrates:
1. Element-wise arithmetic operations (+, -, *, /, **).
2. Standard vs. in-place tensor operations (e.g. add vs add_).
3. Matrix Multiplication in PyTorch:
   - torch.mm() for 2D matrices
   - @ operator and torch.matmul() for flexible multi-dimensional batch products
4. Tensor Broadcasting rules and concrete log feature standardization.
5. Reduction and aggregation functions (sum, mean, max, argmax) across tensor axes.
"""

import torch

torch.manual_seed(42)

print("=" * 75)
print("AUTOOPS AI – PYTORCH TENSOR OPERATIONS & BROADCASTING")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Element-Wise Arithmetic Operations
# ---------------------------------------------------------------------------
print("\n--- 1. ELEMENT-WISE ARITHMETIC ---")
a = torch.tensor([2.0, 4.0, 6.0])
b = torch.tensor([1.0, 2.0, 3.0])

print(f"Tensor a: {a}")
print(f"Tensor b: {b}\n")
print(f"Addition (a + b)       : {a + b}")
print(f"Subtraction (a - b)    : {a - b}")
print(f"Multiplication (a * b) : {a * b} (Hadamard element-wise product)")
print(f"Division (a / b)       : {a / b}")
print(f"Power (a ** 2)         : {a ** 2}")

# In-place operations (denoted by trailing underscore in PyTorch)
# Modifies memory directly without allocating new tensors
c = torch.tensor([10.0, 20.0])
c.add_(5.0)  # In-place addition
print(f"In-place c.add_(5.0)   : {c} (Direct memory modification)")

# ---------------------------------------------------------------------------
# 2. Matrix Multiplication
# ---------------------------------------------------------------------------
print("\n--- 2. MATRIX MULTIPLICATION (DENSE LAYER FORWARD PASS) ---")
# Suppose we have a batch of 3 log messages, each with 4 features:
# Input X: Shape (3, 4)
X_batch = torch.tensor([
    [0.1, 0.2, 0.0, 0.5],   # Log 1: Healthy
    [2.5, 4.0, 1.0, 0.8],   # Log 2: Warning
    [5.0, 9.2, 3.0, 1.0]    # Log 3: Error
], dtype=torch.float32)

# Weight matrix W: Shape (4, 2) projecting 4 input features to 2 hidden units
W_layer = torch.tensor([
    [ 0.8, -0.5],
    [ 1.2,  0.4],
    [-0.3,  1.5],
    [ 0.5, -0.2]
], dtype=torch.float32)

# Bias vector b: Shape (2,)
b_layer = torch.tensor([0.25, -0.10], dtype=torch.float32)

# Three equivalent ways to compute matrix product:
# 1. Using @ operator (standard Python matrix multiplication)
Z_matmul_op = X_batch @ W_layer + b_layer
# 2. Using torch.matmul()
Z_matmul_fn = torch.matmul(X_batch, W_layer) + b_layer
# 3. Using torch.mm() (strict 2D matrix multiplication)
Z_mm = torch.mm(X_batch, W_layer) + b_layer

print(f"Input batch X shape  : {X_batch.shape} (3 logs, 4 features)")
print(f"Weight matrix W shape: {W_layer.shape} (4 inputs, 2 hidden units)")
print(f"Bias vector b shape  : {b_layer.shape} (2 hidden biases)\n")
print("Resulting Linear Activation Z = X @ W + b (Shape: 3x2):\n", Z_matmul_op)

assert torch.allclose(Z_matmul_op, Z_matmul_fn), "Matrix operators must match!"

# ---------------------------------------------------------------------------
# 3. Broadcasting Rules
# ---------------------------------------------------------------------------
print("\n--- 3. BROADCASTING RULES ---")
print("""Two tensors are 'broadcastable' if, starting from trailing dimensions:
1. The dimensions are equal, OR
2. One of the dimensions is 1.

Example: Feature Standardization (Zero Mean & Unit Variance) across a log batch.
Batch X shape: (3, 4)
Mean vector  : (1, 4) -> Automatically expanded to (3, 4) during subtraction!
""")

feature_means = X_batch.mean(dim=0, keepdim=True)  # Shape: (1, 4)
feature_stds = X_batch.std(dim=0, keepdim=True) + 1e-8

# (3, 4) - (1, 4) broadcasts cleanly across all 3 rows
X_standardized = (X_batch - feature_means) / feature_stds

print(f"Feature Means (1, 4) :\n{feature_means.round(decimals=3)}")
print(f"Standardized Batch X :\n{X_standardized.round(decimals=3)}")

# ---------------------------------------------------------------------------
# 4. Aggregation and Reductions
# ---------------------------------------------------------------------------
print("\n--- 4. AGGREGATIONS AND REDUCTIONS ---")
# Log probabilities for 3 classes: [INFO, WARNING, ERROR] across 3 samples
class_probabilities = torch.tensor([
    [0.85, 0.10, 0.05],  # Sample 1: Clear INFO
    [0.15, 0.70, 0.15],  # Sample 2: Clear WARNING
    [0.02, 0.08, 0.90]   # Sample 3: Clear ERROR
])

print("Class Probabilities (3 logs x 3 classes):\n", class_probabilities)

# Sum across classes (dim=1) -> Should all equal 1.0
row_sums = class_probabilities.sum(dim=1)
print(f"Row sums across classes (dim=1)  : {row_sums}")

# Highest probability and predicted class index (argmax)
max_probs, predicted_indices = torch.max(class_probabilities, dim=1)
classes = ["INFO", "WARNING", "ERROR"]

print("\nModel Prediction Extraction via torch.max / torch.argmax:")
for i in range(len(predicted_indices)):
    idx = predicted_indices[i].item()
    conf = max_probs[i].item() * 100
    print(f"  Log {i+1}: Predicted [{classes[idx]:<7}] with {conf:.1f}% confidence")

print("\n" + "=" * 75)
print("MODULE COMPLETE: Tensor operations and broadcasting verified.")
print("=" * 75)
