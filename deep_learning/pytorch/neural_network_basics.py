"""neural_network_basics.py - Building Neural Networks with torch.nn.

AutoOps AI – Deep Learning: PyTorch Fundamentals

This script demonstrates:
1. Building neural networks using torch.nn.Module.
2. The roles of __init__() (defining layers) and forward() (defining data flow).
3. Core PyTorch layer building blocks:
   - nn.Linear (Fully-connected dense layer)
   - nn.ReLU, nn.Tanh, nn.Sigmoid, nn.Softmax
   - nn.Dropout
4. Building models using nn.Sequential vs. custom nn.Module classes.
5. Parameter inspection: model.parameters(), model.named_parameters(), and total parameter counts.
6. Clean visual / textual representation of network architecture.
"""

import torch
import torch.nn as nn

torch.manual_seed(42)

print("=" * 75)
print("AUTOOPS AI – BUILDING NEURAL NETWORKS WITH TORCH.NN")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Understanding torch.nn.Module
# ---------------------------------------------------------------------------
print("\n--- 1. WHAT IS TORCH.NN.MODULE? ---")
print("""torch.nn.Module is the base class for ALL neural network components in PyTorch.
Every model and every sub-layer subclasses nn.Module.

Key Responsibilities:
1. __init__(): Instantiates layers, weights, and modules.
2. forward() : Defines the forward computation graph (how inputs flow to outputs).
               PyTorch automatically calls forward() when the instance is called: model(x).
3. Parameter Tracking: Automatically tracks all internal weights and biases for Autograd.
""")

# ---------------------------------------------------------------------------
# 2. Custom Neural Network: AutoOps Log Classifier
# ---------------------------------------------------------------------------
print("--- 2. CUSTOM NN.MODULE ARCHITECTURE ---")

class AutoOpsLogClassifier(nn.Module):
    """
    3-Layer Multi-Layer Perceptron (MLP) for software log classification.
    Inputs : 6 normalized telemetry metrics
    Hidden1: 16 neurons with ReLU + Dropout(0.20)
    Hidden2: 8 neurons with ReLU
    Outputs: 3 raw logit scores [INFO, WARNING, ERROR]
    """
    def __init__(self, input_dim=6, num_classes=3):
        super().__init__()
        # Layer 1: Dense projection + non-linearity + regularization
        self.fc1 = nn.Linear(in_features=input_dim, out_features=16)
        self.relu1 = nn.ReLU()
        self.dropout = nn.Dropout(p=0.20)
        
        # Layer 2: Hidden bottleneck layer
        self.fc2 = nn.Linear(in_features=16, out_features=8)
        self.relu2 = nn.ReLU()
        
        # Layer 3: Output classification logits
        self.out = nn.Linear(in_features=8, out_features=num_classes)
        
    def forward(self, x):
        # Forward pass defines the execution sequence
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.relu2(x)
        
        logits = self.out(x)
        return logits

model_custom = AutoOpsLogClassifier(input_dim=6, num_classes=3)
print("Model Representation (print(model)):\n", model_custom)

# ---------------------------------------------------------------------------
# 3. Architectural Diagram (Textual / Visual Graph)
# ---------------------------------------------------------------------------
print("\n--- 3. ARCHITECTURE DIAGRAM ---")
print("""
[Input Tensor] (Batch Size, 6 features)
      │
      ▼
┌───────────────┐
│  Linear(6, 16)│  Weights: (16, 6) = 96 params | Bias: 16 params
└───────┬───────┘
      │
      ▼
┌───────────────┐
│     ReLU      │  Non-linear activation
└───────┬───────┘
      │
      ▼
┌───────────────┐
│ Dropout(0.20) │  Regularization (zeroes 20% of activations in training)
└───────┬───────┘
      │
      ▼
┌───────────────┐
│  Linear(16, 8)│  Weights: (8, 16) = 128 params | Bias: 8 params
└───────┬───────┘
      │
      ▼
┌───────────────┐
│     ReLU      │  Non-linear activation
└───────┬───────┘
      │
      ▼
┌───────────────┐
│  Linear(8, 3) │  Weights: (3, 8) = 24 params | Bias: 3 params
└───────┬───────┘
      │
      ▼
[Raw Output Logits] (Batch Size, 3 classes: INFO, WARNING, ERROR)
""")

# ---------------------------------------------------------------------------
# 4. Parameter Inspection and Counting
# ---------------------------------------------------------------------------
print("--- 4. PARAMETER INSPECTION ---")
total_params = 0
trainable_params = 0

print(f"{'Layer Name':<20} | {'Parameter Shape':<18} | {'Param Count':<12} | {'Requires Grad':<15}")
print("-" * 72)

for name, param in model_custom.named_parameters():
    count = param.numel()
    total_params += count
    if param.requires_grad:
        trainable_params += count
    print(f"{name:<20} | {str(list(param.shape)):<18} | {count:<12} | {str(param.requires_grad):<15}")

print("-" * 72)
print(f"Total Model Parameters     : {total_params}")
print(f"Trainable Parameters       : {trainable_params}")

# ---------------------------------------------------------------------------
# 5. Building Sequential Models via nn.Sequential
# ---------------------------------------------------------------------------
print("\n--- 5. SEQUENTIAL MODELS (NN.SEQUENTIAL) ---")
print("For simple feed-forward stacks without branching, nn.Sequential is more concise:")

model_sequential = nn.Sequential(
    nn.Linear(6, 16),
    nn.ReLU(),
    nn.Dropout(p=0.20),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 3)
)

print(model_sequential)

# ---------------------------------------------------------------------------
# 6. Sample Forward Pass Verification
# ---------------------------------------------------------------------------
print("\n--- 6. VERIFYING FORWARD INFERENCE ---")
# Create dummy batch of 2 logs with 6 features each
sample_batch = torch.tensor([
    [0.1, 0.05, 0.12, 0.35, 0.0, 0.45],   # Normal routine telemetry
    [4.2, 0.10, 5.80, 0.95, 3.0, 0.85]    # High-error, high-latency outage
], dtype=torch.float32)

# Evaluation mode disables dropout
model_custom.eval()
with torch.no_grad():
    raw_logits = model_custom(sample_batch)
    probabilities = torch.softmax(raw_logits, dim=-1)

classes = ["INFO", "WARNING", "ERROR"]

print(f"Input batch shape : {sample_batch.shape}")
print(f"Output logits shape: {raw_logits.shape} (Batch x Classes)")
print("Softmax Predictions:")
for i in range(len(sample_batch)):
    probs = probabilities[i]
    pred_idx = torch.argmax(probs).item()
    print(f"  Log {i+1}: Predicted [{classes[pred_idx]}] | Probs: INFO={probs[0]*100:.1f}%, WARN={probs[1]*100:.1f}%, ERR={probs[2]*100:.1f}%")

print("\n" + "=" * 75)
print("MODULE COMPLETE: Neural network modeling with torch.nn verified.")
print("=" * 75)
