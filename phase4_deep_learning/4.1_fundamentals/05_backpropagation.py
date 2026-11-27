"""05_backpropagation.py - Learning via Gradient Descent and the Chain Rule.

AutoOps AI – Phase 4.1: Deep Learning Fundamentals

This script demonstrates:
1. The purpose of Backpropagation in neural networks.
2. The mathematics of the Chain Rule of calculus.
3. The 4-step Deep Learning Training Loop:
   Step 1: Forward Propagation (Compute prediction y_hat)
   Step 2: Loss Computation (Quantify error L)
   Step 3: Backpropagation (Compute gradients dL/dw and dL/db via Chain Rule)
   Step 4: Parameter Update (Gradient Descent: w = w - learning_rate * dL/dw)
4. A complete, reproducible numerical example showing loss reduction after updates.
"""

import numpy as np

# Set fixed seed for deterministic numerical verification
np.random.seed(42)

print("=" * 70)
print("AUTOOPS AI – PHASE 4.1: DEEP LEARNING FUNDAMENTALS")
print("MODULE 05: BACKPROPAGATION & GRADIENT DESCENT")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. Theoretical Concepts
# ---------------------------------------------------------------------------
print("\n--- 1. WHAT IS BACKPROPAGATION? ---")
print("""During Forward Propagation, inputs flow forward to generate a prediction y_hat,
and a Loss function evaluates the mistake.

Backpropagation answers the question:
  'How much did each individual weight and bias in the network contribute to the total error?'

It computes the partial derivative (gradient) of the Loss with respect to every parameter:
  ∂Loss / ∂w   and   ∂Loss / ∂b

Once gradients are known, Gradient Descent nudges each parameter in the opposite direction
of its gradient to reduce error:
  w_new = w_old - (learning_rate * ∂Loss / ∂w)
""")

# ---------------------------------------------------------------------------
# 2. The Chain Rule Explained
# ---------------------------------------------------------------------------
print("--- 2. THE CHAIN RULE OF CALCULUS ---")
print("""Suppose:
  z = w * x + b           (Linear transformation)
  a = σ(z)                (Activation function)
  L = 1/2 * (y - a)^2     (Squared error loss)

To find how weight w impacts Loss L, we chain together intermediate rates of change:
  ∂L / ∂w = (∂L / ∂a) * (∂a / ∂z) * (∂z / ∂w)

Where:
  1. ∂L / ∂a = -(y - a) = (a - y)      [How loss changes with respect to activation]
  2. ∂a / ∂z = σ(z) * (1 - σ(z))       [Derivative of Sigmoid activation]
  3. ∂z / ∂w = x                       [Derivative of linear sum with respect to weight]
  4. ∂z / ∂b = 1                       [Derivative of linear sum with respect to bias]
""")

# ---------------------------------------------------------------------------
# 3. End-to-End Numerical Walkthrough
# ---------------------------------------------------------------------------
print("--- 3. STEP-BY-STEP NUMERICAL WALKTHROUGH ---")

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_derivative(a):
    # If a = sigmoid(z), then da/dz = a * (1 - a)
    return a * (1.0 - a)

# Single training sample representing an AutoOps log event:
# x = 2.0 (high error frequency)
# y = 1.0 (True outage incident)
x = 2.0
y_true = 1.0

# Initial arbitrary weights and bias:
w = 0.80
b = -0.50
learning_rate = 0.50

print(f"Sample Input (x)     : {x}")
print(f"True Target (y)      : {y_true}")
print(f"Initial Weight (w)   : {w:.4f}")
print(f"Initial Bias (b)     : {b:.4f}")
print(f"Learning Rate (α)    : {learning_rate:.2f}\n")

# ===========================================================================
# STEP 1: FORWARD PROPAGATION
# ===========================================================================
z = (w * x) + b
y_hat = sigmoid(z)
initial_loss = 0.5 * (y_true - y_hat) ** 2

print("[STEP 1: FORWARD PASS]")
print(f"  Weighted sum (z)     = ({w} * {x}) + ({b}) = {z:.4f}")
print(f"  Prediction (y_hat)   = σ({z:.4f}) = {y_hat:.4f}")
print(f"  Initial Squared Loss = 0.5 * ({y_true} - {y_hat:.4f})^2 = {initial_loss:.6f}")

# ===========================================================================
# STEP 2: BACKPROPAGATION (CHAIN RULE GRADIENTS)
# ===========================================================================
# 1. Gradient of loss with respect to activation: ∂L/∂y_hat
dL_dyhat = (y_hat - y_true)

# 2. Gradient of activation with respect to pre-activation: ∂y_hat/∂z
dyhat_dz = sigmoid_derivative(y_hat)

# 3. Error term at the neuron (delta): δ = ∂L/∂z = (∂L/∂y_hat) * (∂y_hat/∂z)
delta = dL_dyhat * dyhat_dz

# 4. Gradient with respect to weight: ∂L/∂w = δ * (∂z/∂w) = delta * x
dL_dw = delta * x

# 5. Gradient with respect to bias: ∂L/∂b = δ * (∂z/∂b) = delta * 1
dL_db = delta * 1.0

print("\n[STEP 2: BACKPROPAGATION - GRADIENTS]")
print(f"  ∂L / ∂y_hat (loss gradient)           = ({y_hat:.4f} - {y_true}) = {dL_dyhat:.4f}")
print(f"  ∂y_hat / ∂z (sigmoid derivative)      = {y_hat:.4f} * (1 - {y_hat:.4f}) = {dyhat_dz:.4f}")
print(f"  δ = ∂L / ∂z (neuron error term)       = {delta:.4f}")
print(f"  ∂L / ∂w (weight gradient = δ * x)     = {delta:.4f} * {x} = {dL_dw:.6f}")
print(f"  ∂L / ∂b (bias gradient = δ * 1)       = {dL_db:.6f}")

# ===========================================================================
# STEP 3: PARAMETER UPDATE (GRADIENT DESCENT)
# ===========================================================================
w_updated = w - (learning_rate * dL_dw)
b_updated = b - (learning_rate * dL_db)

print("\n[STEP 3: PARAMETER UPDATE (GRADIENT DESCENT)]")
print(f"  New Weight (w) = {w:.4f} - ({learning_rate} * {dL_dw:.4f}) = {w_updated:.6f}")
print(f"  New Bias (b)   = {b:.4f} - ({learning_rate} * {dL_db:.4f}) = {b_updated:.6f}")

# ===========================================================================
# STEP 4: VERIFICATION FORWARD PASS
# ===========================================================================
z_new = (w_updated * x) + b_updated
y_hat_new = sigmoid(z_new)
updated_loss = 0.5 * (y_true - y_hat_new) ** 2

print("\n[STEP 4: VERIFICATION FORWARD PASS WITH UPDATED PARAMETERS]")
print(f"  New Prediction (y_hat) = σ({z_new:.4f}) = {y_hat_new:.4f} (Closer to true label {y_true}!)")
print(f"  New Squared Loss       = {updated_loss:.6f}")
loss_reduction = initial_loss - updated_loss
print(f"  Loss Reduction         = {loss_reduction:.6f} (Decrease of {(loss_reduction/initial_loss)*100:.2f}%)")

assert updated_loss < initial_loss, "Mathematical guarantee: Gradient descent must reduce loss!"
print("  ✓ Mathematical Guarantee Confirmed: Loss strictly decreased after gradient update.")

# ---------------------------------------------------------------------------
# 4. Multi-Step Training Iteration Demonstration
# ---------------------------------------------------------------------------
print("\n--- 4. MULTI-STEP LEARNING TRAJECTORY (10 ITERATIONS) ---")
w_iter = 0.80
b_iter = -0.50

print(f"{'Epoch':<6} | {'Weight (w)':<12} | {'Bias (b)':<10} | {'Prediction':<12} | {'Loss':<10}")
print("-" * 60)

for epoch in range(1, 11):
    # Forward pass
    z_cur = (w_iter * x) + b_iter
    y_pred_cur = sigmoid(z_cur)
    cur_loss = 0.5 * (y_true - y_pred_cur) ** 2

    print(f"{epoch:<6} | {w_iter:<12.4f} | {b_iter:<10.4f} | {y_pred_cur:<12.4f} | {cur_loss:<10.6f}")

    # Backward pass & update
    delta_cur = (y_pred_cur - y_true) * sigmoid_derivative(y_pred_cur)
    w_iter -= learning_rate * (delta_cur * x)
    b_iter -= learning_rate * (delta_cur * 1.0)

print("-" * 60)
print(f"After 10 epochs, prediction converged from 0.7503 to {y_pred_cur:.4f} (Target: {y_true})")

print("\n" + "=" * 70)
print("MODULE 05 COMPLETE: Backpropagation and parameter updates verified.")
print("=" * 70)
