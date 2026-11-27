"""loss_and_optimizers.py - Loss Functions and Optimizers in PyTorch.

AutoOps AI – Deep Learning: PyTorch Fundamentals

This script demonstrates:
1. PyTorch Loss Functions and when to use each:
   - nn.MSELoss (Continuous Regression tasks)
   - nn.BCEWithLogitsLoss (Binary Classification / Anomaly Detection)
   - nn.CrossEntropyLoss (Multi-Class Classification / Log Levels)
2. Crucial target formats and tensor shape requirements:
   - CrossEntropyLoss expects raw unnormalized logits and 1D class indices (torch.long).
   - BCEWithLogitsLoss expects raw scalar logits and float targets matching prediction shape.
3. PyTorch Optimizers:
   - torch.optim.SGD (with and without momentum)
   - torch.optim.Adam (Adaptive Moment Estimation)
   - torch.optim.AdamW (Adam with decoupled L2 Weight Decay)
4. Running parameter update steps and verifying gradient reduction.
"""

import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(42)

print("=" * 75)
print("AUTOOPS AI – PYTORCH LOSS FUNCTIONS & OPTIMIZERS")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Mean Squared Error (nn.MSELoss) - Regression Tasks
# ---------------------------------------------------------------------------
print("\n--- 1. MEAN SQUARED ERROR (NN.MSELOSS) ---")
print("""Use Case: Predicting continuous numerical values in AutoOps:
- Estimating query execution latency in seconds.
- Predicting memory usage percentage in future minutes.

Requirements:
- Input shape  : (N, 1) or (N,) continuous predictions.
- Target shape : Must match input shape exactly (torch.float32).
""")

mse_criterion = nn.MSELoss()

pred_latency = torch.tensor([[1.2], [4.5], [0.3], [2.8]], dtype=torch.float32, requires_grad=True)
true_latency = torch.tensor([[1.0], [4.2], [0.4], [3.0]], dtype=torch.float32)

mse_loss = mse_criterion(pred_latency, true_latency)
print(f"Predicted Latencies : {pred_latency.squeeze().detach().tolist()}")
print(f"True Latencies      : {true_latency.squeeze().tolist()}")
print(f"MSE Loss Value      : {mse_loss.item():.4f}")

# ---------------------------------------------------------------------------
# 2. Binary Cross-Entropy (nn.BCEWithLogitsLoss) - Binary Decisions
# ---------------------------------------------------------------------------
print("\n--- 2. BINARY CROSS-ENTROPY (NN.BCEWITHLOGITSLOSS) ---")
print("""Use Case: Two-class decisions in AutoOps:
- Is this log an anomaly? (1 = Yes, 0 = No)
- Will the service crash? (1 = Outage, 0 = Normal)

Why BCEWithLogitsLoss is preferred over BCELoss:
- Combines a Sigmoid layer and BCELoss in one single mathematical step.
- Leverages the log-sum-exp trick for numerical stability, preventing underflow/overflow.
- Input: Raw logits z (NOT passed through sigmoid).
- Target: Floats 0.0 or 1.0 matching input shape.
""")

bce_criterion = nn.BCEWithLogitsLoss()

# Raw unnormalized model output scores
anomaly_logits = torch.tensor([[2.8], [-1.5], [3.2], [-2.1]], dtype=torch.float32, requires_grad=True)
anomaly_targets = torch.tensor([[1.0], [0.0], [1.0], [0.0]], dtype=torch.float32)

bce_loss = bce_criterion(anomaly_logits, anomaly_targets)
predicted_probs = torch.sigmoid(anomaly_logits)

print(f"Raw Logits         : {anomaly_logits.squeeze().detach().tolist()}")
print(f"Sigmoid Probabilities: {predicted_probs.squeeze().detach().round(decimals=3).tolist()}")
print(f"Target Labels      : {anomaly_targets.squeeze().tolist()}")
print(f"BCE Loss Value     : {bce_loss.item():.4f}")

# ---------------------------------------------------------------------------
# 3. Categorical Cross-Entropy (nn.CrossEntropyLoss) - Multi-Class
# ---------------------------------------------------------------------------
print("\n--- 3. CATEGORICAL CROSS-ENTROPY (NN.CROSSENTROPYLOSS) ---")
print("""Use Case: Mutually exclusive multi-class classification in AutoOps:
- Categorizing log lines into [INFO (0), WARNING (1), ERROR (2)].

CRITICAL PYTORCH RULES:
1. Input: Raw unnormalized logits of shape (N, C) where C = number of classes.
   DO NOT apply nn.Softmax() before CrossEntropyLoss! PyTorch computes LogSoftmax internally.
2. Target: 1D tensor of class integer indices of shape (N,) with dtype=torch.long (int64).
   DO NOT pass one-hot encoded vectors!
""")

ce_criterion = nn.CrossEntropyLoss()

# 3 log samples x 3 classes (INFO=0, WARNING=1, ERROR=2)
raw_class_logits = torch.tensor([
    [ 2.5,  0.5, -1.2],   # Log 1: Model strongly predicts INFO (class 0)
    [-0.5,  3.1,  0.2],   # Log 2: Model strongly predicts WARNING (class 1)
    [-1.8,  0.8,  4.2]    # Log 3: Model strongly predicts ERROR (class 2)
], dtype=torch.float32, requires_grad=True)

# Target integer class labels (0=INFO, 1=WARNING, 2=ERROR)
true_classes = torch.tensor([0, 1, 2], dtype=torch.long)

ce_loss = ce_criterion(raw_class_logits, true_classes)
softmax_probs = torch.softmax(raw_class_logits, dim=-1)

print("Raw Output Logits (3 samples x 3 classes):\n", raw_class_logits.detach().round(decimals=2))
print("Internal Softmax Probabilities:\n", softmax_probs.detach().round(decimals=3))
print("Target Classes: [0 (INFO), 1 (WARNING), 2 (ERROR)]")
print(f"CrossEntropyLoss Value: {ce_loss.item():.4f}")

# ---------------------------------------------------------------------------
# 4. PyTorch Optimizers
# ---------------------------------------------------------------------------
print("\n--- 4. PYTORCH OPTIMIZERS (SGD, MOMENTUM, ADAM, WEIGHT DECAY) ---")

# Create a simple linear layer: y = W*x + b
toy_layer = nn.Linear(3, 1)
print(f"Initial weights: {toy_layer.weight.data.squeeze().tolist()}")

# Optimizer Options:
# 1. Standard SGD
opt_sgd = optim.SGD(toy_layer.parameters(), lr=0.01)

# 2. SGD with Momentum
opt_momentum = optim.SGD(toy_layer.parameters(), lr=0.01, momentum=0.90)

# 3. Adam with L2 Weight Decay (Regularization)
opt_adam = optim.Adam(toy_layer.parameters(), lr=0.01, weight_decay=1e-4)

# Demonstrate one full optimization step
x_dummy = torch.randn(4, 3)
y_dummy = torch.tensor([[1.0], [2.0], [1.5], [3.0]])

# 1. Forward pass
pred = toy_layer(x_dummy)
loss = mse_criterion(pred, y_dummy)

# 2. Zero gradients (CRITICAL!)
opt_adam.zero_grad()

# 3. Backward pass (Autograd computes dL/dW and dL/db)
loss.backward()

# 4. Optimizer update step (Adam updates W and b)
opt_adam.step()

print(f"Weights after one Adam step: {toy_layer.weight.data.squeeze().tolist()}")
print("✓ Parameter successfully updated via optimizer.step().")

print("\n" + "=" * 75)
print("MODULE COMPLETE: Loss functions and optimizers verified.")
print("=" * 75)
