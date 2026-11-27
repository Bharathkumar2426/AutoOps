"""tensor_basics.py - PyTorch Tensor Fundamentals.

AutoOps AI – Deep Learning: PyTorch Fundamentals

This script demonstrates:
1. What PyTorch is and what tensors represent.
2. Tensor creation methods (from Python lists, zeros, ones, randn, arange).
3. Tensor attributes: shape, dimensions (ndim), data types (dtype), and memory device.
4. Indexing, slicing, and filtering.
5. Shape transformations: view(), reshape(), squeeze(), unsqueeze(), and flatten().
6. Zero-copy bridge between NumPy arrays and PyTorch tensors.
"""

import numpy as np
import torch

# Fixed seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

print("=" * 75)
print("AUTOOPS AI – PYTORCH FUNDAMENTALS: TENSOR BASICS")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. What is PyTorch and What is a Tensor?
# ---------------------------------------------------------------------------
print("\n--- 1. WHAT IS A TENSOR? ---")
print("""PyTorch is an open-source machine learning framework providing:
1. An n-dimensional Tensor library (similar to NumPy, but capable of GPU acceleration).
2. An automatic differentiation engine (Autograd) that tracks operations to compute gradients.
3. High-level deep learning primitives (torch.nn, torch.optim).

A Tensor is a multi-dimensional array of numbers:
- Scalar (Rank 0) : A single number (e.g. loss = 0.245)
- Vector (Rank 1) : A 1D array of features (e.g. [err_count, latency, retries])
- Matrix (Rank 2) : A 2D table of samples x features (e.g. batch of 32 logs)
- Tensor (Rank 3+): 3D sequence of logs [batch_size, sequence_length, features]
""")

# ---------------------------------------------------------------------------
# 2. Tensor Creation
# ---------------------------------------------------------------------------
print("--- 2. TENSOR CREATION METHODS ---")

# From Python list
t_from_list = torch.tensor([1.2, 4.5, 0.85], dtype=torch.float32)

# Special constructors
t_zeros = torch.zeros((2, 3), dtype=torch.float32)
t_ones = torch.ones((2, 3), dtype=torch.float32)
t_rand = torch.randn((3, 3))  # Standard normal distribution (mean 0, std 1)
t_range = torch.arange(start=0, end=10, step=2)  # [0, 2, 4, 6, 8]

print(f"From list : {t_from_list}")
print(f"Zeros (2x3):\n{t_zeros}")
print(f"Random (3x3):\n{t_rand.round(decimals=3)}")
print(f"Arange    : {t_range}")

# ---------------------------------------------------------------------------
# 3. Tensor Attributes
# ---------------------------------------------------------------------------
print("\n--- 3. TENSOR ATTRIBUTES ---")
sample_tensor = torch.randn(4, 3, dtype=torch.float32)

print(f"Tensor data:\n{sample_tensor.round(decimals=3)}")
print(f"Shape / Size : {sample_tensor.shape} (or {sample_tensor.size()})")
print(f"Dimensions   : {sample_tensor.ndim}D tensor")
print(f"Data type    : {sample_tensor.dtype}")
print(f"Device       : {sample_tensor.device} (CPU or CUDA GPU)")
print(f"Item count   : {sample_tensor.numel()} total elements")

# ---------------------------------------------------------------------------
# 4. Slicing and Indexing
# ---------------------------------------------------------------------------
print("\n--- 4. SLICING AND INDEXING ---")
# Suppose a tensor represents 4 log entries with 3 features: [errors, latency, retries]
logs_tensor = torch.tensor([
    [0.0, 0.25, 0.0],   # Log 1: INFO
    [1.0, 3.20, 1.0],   # Log 2: WARNING
    [4.0, 8.50, 3.0],   # Log 3: ERROR
    [0.0, 0.10, 0.0]    # Log 4: INFO
])

print("Full Log Batch (4 logs, 3 features):\n", logs_tensor)
print("First log entry (row 0)           :", logs_tensor[0])
print("Latency column across all logs    :", logs_tensor[:, 1])
print("Subset (Logs 1-2, first 2 metrics):\n", logs_tensor[1:3, :2])

# Boolean masking (extracting logs with latency > 1.0s)
latency_mask = logs_tensor[:, 1] > 1.0
print("Logs with Latency > 1.0s:\n", logs_tensor[latency_mask])

# ---------------------------------------------------------------------------
# 5. Shape Transformations
# ---------------------------------------------------------------------------
print("\n--- 5. SHAPE TRANSFORMATIONS ---")
raw_data = torch.arange(12)  # 1D with 12 elements: [0, 1, ..., 11]
print("Original 1D shape:", raw_data.shape, "->", raw_data)

# view() and reshape()
reshaped_2x6 = raw_data.view(2, 6)
reshaped_3x4 = raw_data.reshape(3, 4)
print("Reshaped to (2, 6):\n", reshaped_2x6)
print("Reshaped to (3, 4):\n", reshaped_3x4)

# unsqueeze() and squeeze()
# Adding a batch dimension (useful when feeding a single log into a model)
single_log = torch.tensor([1.5, 4.2, 2.0])  # Shape: (3,)
batched_log = single_log.unsqueeze(dim=0)    # Shape: (1, 3)
squeezed_log = batched_log.squeeze(dim=0)    # Back to: (3,)

print(f"Original shape       : {single_log.shape}")
print(f"After unsqueeze(0)   : {batched_log.shape} (Added batch dimension)")
print(f"After squeeze(0)     : {squeezed_log.shape} (Removed singleton dimension)")

# ---------------------------------------------------------------------------
# 6. Zero-Copy NumPy <-> PyTorch Bridge
# ---------------------------------------------------------------------------
print("\n--- 6. NUMPY AND PYTORCH INTEROPERABILITY ---")
# PyTorch tensors and NumPy arrays share the same underlying memory buffer when converted on CPU.
# Modifying one alters the other without memory duplication!

np_arr = np.array([10.0, 20.0, 30.0], dtype=np.float32)
torch_from_np = torch.from_numpy(np_arr)
back_to_np = torch_from_np.numpy()

print(f"Original NumPy array  : {np_arr}")
print(f"Converted Torch tensor: {torch_from_np}")

# Demonstrate in-place shared memory mutation
torch_from_np[0] = 999.0
print("\nAfter setting torch_from_np[0] = 999.0:")
print(f"  NumPy array now shows: {np_arr[0]} (Shared memory verified!)")
assert np_arr[0] == 999.0, "NumPy array must reflect tensor modification!"

print("\n" + "=" * 75)
print("MODULE COMPLETE: PyTorch tensor fundamentals successfully verified.")
print("=" * 75)
