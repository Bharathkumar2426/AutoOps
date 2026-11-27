"""device_management.py - Hardware Acceleration and Device Agnostic PyTorch Code.

AutoOps AI – Deep Learning: PyTorch Fundamentals

This script demonstrates:
1. Detecting available computing hardware (CPU vs. NVIDIA CUDA GPU).
2. Writing device-agnostic PyTorch code that runs on any machine without modification.
3. Moving tensors between CPU and GPU devices using .to(device).
4. Moving neural network models to the active device.
5. Handling CPU fallback gracefully when no GPU is present.
6. The critical rule: Tensors and models MUST reside on the SAME device to perform math.
"""

import torch
import torch.nn as nn

print("=" * 75)
print("AUTOOPS AI – PYTORCH DEVICE MANAGEMENT (CPU / CUDA GPU)")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Hardware Inspection and Device Detection
# ---------------------------------------------------------------------------
print("\n--- 1. HARDWARE DETECTION ---")
cuda_available = torch.cuda.is_available()
print(f"CUDA Available on this machine: {cuda_available}")

if cuda_available:
    gpu_count = torch.cuda.device_count()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Found {gpu_count} GPU device(s). Primary GPU: {gpu_name}")
else:
    print("No CUDA-capable GPU detected or PyTorch CPU build installed.")
    print("Falling back gracefully to host CPU execution.")

# The standard industrial device-agnostic idiom:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nActive Target Device: [{device.type.upper()}] (torch.device('{device}'))")

# ---------------------------------------------------------------------------
# 2. Moving Tensors Between Devices
# ---------------------------------------------------------------------------
print("\n--- 2. TENSOR ALLOCATION AND MOVEMENT ---")

# By default, PyTorch creates tensors in system CPU memory:
cpu_tensor = torch.randn(3, 3)
print(f"Default Tensor device: {cpu_tensor.device}")

# Move tensor to target device (GPU if available, CPU otherwise)
target_tensor = cpu_tensor.to(device)
print(f"Moved to target device: {target_tensor.device}")

# Demonstrating explicit movement:
# Tensors can always be sent back to CPU explicitly (e.g. for NumPy conversion)
back_to_cpu = target_tensor.cpu()
print(f"Explicitly returned to CPU: {back_to_cpu.device}")

# ---------------------------------------------------------------------------
# 3. Moving Neural Networks to Device
# ---------------------------------------------------------------------------
print("\n--- 3. MODEL DEVICE ALLOCATION ---")

# Define a small 2-layer log classifier model
class MiniLogClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, 3)
        
    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

model = MiniLogClassifier()
print("Initial model parameter device (before .to(device)):")
for name, param in model.named_parameters():
    print(f"  {name:<15} on {param.device}")

# Move entire model to active device in one call:
model.to(device)
print(f"\nAfter model.to(device='{device}'):")
for name, param in model.named_parameters():
    print(f"  {name:<15} on {param.device}")

# ---------------------------------------------------------------------------
# 4. Device Matching: The Most Common PyTorch Trap
# ---------------------------------------------------------------------------
print("\n--- 4. THE DEVICE MISMATCH TRAP ---")
print("""CRITICAL RULE IN PYTORCH:
Inputs and model parameters MUST be on the exact same device.
If a tensor is on CPU and the model is on GPU (CUDA), PyTorch raises:
  RuntimeError: Expected all tensors to be on the same device, but found at least two devices...

Correct Design Pattern:
  # 1. Move model to device
  model.to(device)
  
  # 2. In training loop, move each incoming batch to device:
  for inputs, labels in dataloader:
      inputs = inputs.to(device)
      labels = labels.to(device)
      outputs = model(inputs)  # Guaranteed matching device!
""")

# Safe verification inference
sample_input = torch.randn(2, 4, device=device)
model.eval()
with torch.no_grad():
    predictions = model(sample_input)

print("Inference Check on Target Device:")
print(f"  Input device : {sample_input.device}")
print(f"  Output device: {predictions.device}")
print(f"  Output logits:\n{predictions.round(decimals=3)}")

print("\n" + "=" * 75)
print("MODULE COMPLETE: Device management and fallback verified.")
print("=" * 75)
