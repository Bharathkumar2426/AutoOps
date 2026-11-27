"""autograd_basics.py - Automatic Differentiation Engine in PyTorch.

AutoOps AI – Deep Learning: PyTorch Fundamentals

This script demonstrates:
1. PyTorch's Autograd engine: Reverse-mode automatic differentiation.
2. Computational Dynamic Graphs (DAGs) and requires_grad=True.
3. Forward computation and inspecting the backward operation (grad_fn).
4. Calling .backward() to calculate exact analytical gradients.
5. Why PyTorch accumulates gradients by default and why zero_grad() is mandatory.
6. Temporarily turning off gradient tracking:
   - torch.no_grad() context manager (for evaluation / inference)
   - .detach() (for creating graph-independent copies)
7. Mathematical comparison proving PyTorch Autograd matches pencil-and-paper calculus.
"""

import torch

print("=" * 75)
print("AUTOOPS AI – PYTORCH AUTOMATIC DIFFERENTIATION (AUTOGRAD)")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Setting up requires_grad
# ---------------------------------------------------------------------------
print("\n--- 1. COMPUTATIONAL GRAPH & REQUIRES_GRAD ---")
print("""When requires_grad=True is set on a tensor, PyTorch automatically records
every mathematical operation performed on it, constructing a Directed Acyclic Graph (DAG).

Leaves of the graph: Tensors created directly by the user (weights w, biases b).
Root of the graph  : The final scalar outcome (usually the Loss L).
""")

# Let's define a scalar function:
#   y = 3 * x^2 + 4 * x + 5
# Analytical Derivative with respect to x:
#   dy/dx = 6 * x + 4
x = torch.tensor(3.0, requires_grad=True)

print(f"Leaf tensor x: {x}")
print(f"requires_grad: {x.requires_grad}")
print(f"Initial grad : {x.grad} (None before backward() is called)")

# Forward pass through mathematical operations
y = 3.0 * (x ** 2) + 4.0 * x + 5.0

print(f"\nForward evaluation y = 3*(3^2) + 4*(3) + 5 = {y.item()}")
print(f"Operation record (grad_fn): {y.grad_fn} (Represents the backward derivative node)")

# ---------------------------------------------------------------------------
# 2. Backward Pass and Gradient Calculation
# ---------------------------------------------------------------------------
print("\n--- 2. COMPUTING GRADIENTS VIA .backward() ---")
# Calling .backward() computes partial derivatives via the chain rule backwards through the DAG:
y.backward()

manual_derivative = 6.0 * x.item() + 4.0

print(f"PyTorch computed gradient (x.grad): {x.grad.item():.4f}")
print(f"Analytical manual calculus (6*x + 4): {manual_derivative:.4f}")
assert torch.isclose(x.grad, torch.tensor(manual_derivative)), "Autograd must match calculus!"
print("✓ Verified: PyTorch Autograd matches manual analytical derivative exactly.")

# ---------------------------------------------------------------------------
# 3. Gradient Accumulation and the Necessity of zero_grad()
# ---------------------------------------------------------------------------
print("\n--- 3. GRADIENT ACCUMULATION TRAP ---")
print("""CRITICAL RULE IN PYTORCH:
PyTorch does NOT overwrite gradients on subsequent .backward() calls;
it ACCUMULATES (adds) them:
  x.grad_new = x.grad_old + newly_computed_grad

Why? In distributed training or RNNs, accumulating gradients across multiple
mini-batches allows simulating larger batch sizes without extra GPU RAM.

However, in standard neural network training loops, forgetting to clear gradients
will cause gradients to explode! You must call optimizer.zero_grad() or x.grad.zero_().
""")

print(f"Current x.grad before second backward: {x.grad.item()}")

# Compute forward and backward again without zeroing
y2 = 3.0 * (x ** 2) + 4.0 * x + 5.0
y2.backward()
print(f"x.grad AFTER second backward (WITHOUT zeroing): {x.grad.item()} (Doubled from {manual_derivative}!)")

# Clearing gradients explicitly using in-place zero_()
x.grad.zero_()
print(f"x.grad after explicit x.grad.zero_()          : {x.grad.item()} (Cleaned!)")

# ---------------------------------------------------------------------------
# 4. Multi-Variable Function (Neuron Simulation)
# ---------------------------------------------------------------------------
print("\n--- 4. MULTI-VARIABLE AUTOGRAD (SINGLE NEURON) ---")
# Forward:
#   z = w * x + b
#   L = 0.5 * (y_true - z)^2
# Suppose:
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x_in = torch.tensor(3.0)  # Input data does NOT require gradients!
y_target = torch.tensor(10.0)

# Forward pass
z = w * x_in + b          # z = 2.0 * 3.0 + 1.0 = 7.0
loss = 0.5 * (y_target - z) ** 2  # loss = 0.5 * (10.0 - 7.0)^2 = 4.5

print(f"Inputs: x={x_in}, w={w}, b={b}, y_target={y_target}")
print(f"Forward z={z.item():.2f}, Loss={loss.item():.4f}")

# Backward pass
loss.backward()

# Analytical Gradients:
# dL/dz = -(y_target - z) = -(10.0 - 7.0) = -3.0
# dL/dw = (dL/dz) * (dz/dw) = -3.0 * 3.0 = -9.0
# dL/db = (dL/dz) * (dz/db) = -3.0 * 1.0 = -3.0
print(f"Autograd dL/dw: {w.grad.item():.4f} (Manual: -9.0000)")
print(f"Autograd dL/db: {b.grad.item():.4f} (Manual: -3.0000)")
assert torch.isclose(w.grad, torch.tensor(-9.0)), "w gradient mismatch!"
assert torch.isclose(b.grad, torch.tensor(-3.0)), "b gradient mismatch!"

# ---------------------------------------------------------------------------
# 5. Disabling Gradient Tracking: torch.no_grad() and .detach()
# ---------------------------------------------------------------------------
print("\n--- 5. DISABLING GRADIENT TRACKING FOR INFERENCE ---")
print("""During model evaluation, validation, or inference, computing gradients wastes
both CPU/GPU memory and execution time.

Two methods to disable gradient tracking:
1. with torch.no_grad(): Context manager that stops building the computational graph.
2. tensor.detach()     : Creates a new tensor sharing the same storage that is cut from the graph.
""")

# Method 1: Context Manager
with torch.no_grad():
    inference_z = w * x_in + b
    print(f"With torch.no_grad() -> requires_grad: {inference_z.requires_grad}")
    print(f"grad_fn: {inference_z.grad_fn} (None because no graph was constructed)")

# Method 2: Detaching
detached_z = z.detach()
print(f"Detached tensor      -> requires_grad: {detached_z.requires_grad}")

print("\n" + "=" * 75)
print("MODULE COMPLETE: Autograd and gradient mechanics verified.")
print("=" * 75)
