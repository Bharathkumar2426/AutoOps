# AutoOps AI – Deep Learning: PyTorch Fundamentals

## 1. Overview & Objective

This module introduces **PyTorch** as the core deep learning framework for the AutoOps AI platform.

Building upon the first-principles mathematics established in the Deep Learning Fundamentals and Neural Network Training modules, PyTorch streamlines model engineering through:
1. **GPU-Accelerated Tensors:** High-performance multidimensional arrays capable of transparent acceleration on NVIDIA CUDA hardware.
2. **Autograd Engine:** Tape-based automatic differentiation that dynamically tracks computational operations and computes exact gradients via reverse-mode backpropagation.
3. **Modular Neural Network Primitives (`torch.nn`):** Clean object-oriented layer abstraction, parameter management, and loss calculations.
4. **Optimization Ecosystem (`torch.optim`):** Production-grade implementations of Adam, AdamW, and SGD with Momentum.

---

## 2. Directory Structure

```text
deep_learning/pytorch/
├── README.md                     # Comprehensive technical documentation & guide
├── tensor_basics.py              # Creation, shapes, types, indexing, and NumPy bridge
├── tensor_operations.py          # Math, matrix multiplication (@), and broadcasting
├── device_management.py          # Device detection (CPU/CUDA), tensor & model movement
├── autograd_basics.py            # Computational graphs, requires_grad, backward(), zero_grad()
├── neural_network_basics.py      # nn.Module, nn.Sequential, layer inspection, and parameters
├── loss_and_optimizers.py        # MSELoss, BCEWithLogits, CrossEntropyLoss, SGD, Adam, AdamW
├── training_pipeline.py          # Complete DataLoader training loop with validation & plotting
├── model_persistence.py          # state_dict saving, loading, and bitwise output verification
├── examples/
│   └── log_classifier_pytorch.py # End-to-end multi-class log classifier on structured telemetry
└── outputs/
    ├── pytorch_training_history.png  # Training and validation loss/accuracy curves
    └── log_classifier_pytorch.pt     # Serialized PyTorch model weights (state_dict)
```

---

## 3. Important PyTorch Concepts & Mathematical Reference

### A. Tensors and Broadcasting
- **Tensor:** A multi-dimensional array with a uniform data type (`torch.float32`, `torch.long`, etc.) allocated on a specific computing device (`cpu` or `cuda:0`).
- **Broadcasting:** Two tensors can be operated on together if trailing dimensions either match or are $1$.

### B. Automatic Differentiation (Autograd)
PyTorch dynamically builds a **Directed Acyclic Graph (DAG)** of operations during the forward pass:
- **`requires_grad=True`:** Instructs Autograd to track all operations performed on leaf parameters.
- **`y.backward()`:** Traverses the DAG in reverse using the Chain Rule to calculate $\frac{\partial y}{\partial x}$ and populates `x.grad`.
- **`optimizer.zero_grad()`:** Clears previous gradients. Without this, PyTorch accumulates (sums) gradients across iterations.
- **`torch.no_grad()`:** Context manager that disables graph construction during evaluation/validation, saving memory and compute.

### C. Neural Network Architecture (`torch.nn.Module`)
```python
import torch.nn as nn

class AutoOpsClassifier(nn.Module):
    def __init__(self, input_dim=6, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(p=0.20),
            nn.Linear(16, num_classes)
        )
    def forward(self, x):
        return self.network(x)
```

### D. Loss Functions and Target Conventions
| Loss Function | Use Case | Expected Input | Expected Target |
| :--- | :--- | :--- | :--- |
| **`nn.MSELoss`** | Regression (e.g. latency) | Continuous $(N, 1)$ | Float $(N, 1)$ matching prediction shape |
| **`nn.BCEWithLogitsLoss`** | Binary (e.g. anomaly flag) | Raw logits $(N, 1)$ | Floats $0.0$ or $1.0$ |
| **`nn.CrossEntropyLoss`** | Multi-Class (e.g. log levels) | Raw logits $(N, C)$ *(No Softmax!)* | 1D Class integers $(N,)$ with `dtype=torch.long` *(Not One-Hot!)* |

---

## 4. Execution Commands & Expected Outputs

Execute all scripts from `D:\projects\AutoOps` in PowerShell using Python 3.12:

### 1. Tensor Fundamentals
```powershell
py -3.12 deep_learning/pytorch/tensor_basics.py
```
**Expected Output:**
- Tensor creation (`zeros`, `ones`, `randn`, `arange`).
- Dimensions, shape, and slicing over log feature rows.
- Shape transformations (`view`, `reshape`, `unsqueeze`, `squeeze`).
- In-place mutation proving shared zero-copy memory between NumPy and PyTorch.

### 2. Tensor Operations & Broadcasting
```powershell
py -3.12 deep_learning/pytorch/tensor_operations.py
```
**Expected Output:**
- Element-wise arithmetic and in-place `add_()`.
- Matrix multiplication: $X \cdot W + b$ using `@`, `torch.matmul()`, and `torch.mm()`.
- Broadcasting across batches for feature standardization.
- `torch.max` and `torch.argmax` for class prediction extraction.

### 3. Device Management (CPU / CUDA GPU)
```powershell
py -3.12 deep_learning/pytorch/device_management.py
```
**Expected Output:**
- Hardware inspection detecting CPU or CUDA device.
- Device-agnostic assignment: `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
- Moving tensors and neural network modules to the target device.
- Explanation of the device mismatch runtime error.

### 4. Automatic Differentiation (Autograd)
```powershell
py -3.12 deep_learning/pytorch/autograd_basics.py
```
**Expected Output:**
- Computational DAG evaluation for $y = 3x^2 + 4x + 5$.
- Autograd gradient $\frac{dy}{dx}$ matching manual calculus ($6x + 4 = 22.0$) exactly.
- Demonstration showing how failing to zero gradients causes accumulation.
- Disabling graphs via `torch.no_grad()` and `.detach()`.

### 5. Building Neural Networks (`torch.nn`)
```powershell
py -3.12 deep_learning/pytorch/neural_network_basics.py
```
**Expected Output:**
- Subclassing `nn.Module` with `__init__()` and `forward()`.
- ASCII architecture diagram of the 3-layer MLP.
- Layer-by-layer parameter counting (275 total trainable parameters).
- Sample forward pass outputting Softmax probabilities.

### 6. Loss Functions & Optimizers
```powershell
py -3.12 deep_learning/pytorch/loss_and_optimizers.py
```
**Expected Output:**
- Demonstrations of `MSELoss`, `BCEWithLogitsLoss`, and `CrossEntropyLoss`.
- Target tensor shape and type requirements.
- Full optimizer step execution with `torch.optim.Adam`.

### 7. Complete Training & Validation Pipeline
```powershell
py -3.12 deep_learning/pytorch/training_pipeline.py
```
**Expected Output:**
- 180-sample telemetry dataset with `DataLoader` batching and shuffling.
- Epoch training progression: Loss decreasing from $> 1.1$ to $< 0.15$; Validation accuracy reaching $> 90\%$.
- Generated visualization saved to `deep_learning/pytorch/outputs/pytorch_training_history.png`.

### 8. Model Saving and Loading
```powershell
py -3.12 deep_learning/pytorch/model_persistence.py
```
**Expected Output:**
- Export of `outputs/log_classifier_pytorch.pt` via `state_dict()`.
- Model architecture reconstruction and checkpoint restoration.
- Bitwise assertion (`torch.equal`) proving predictions before and after loading are 100% identical.

### 9. Practical Inference Demo
```powershell
py -3.12 deep_learning/pytorch/examples/log_classifier_pytorch.py
```
**Expected Output:**
- Feature extraction from 3 sample log messages.
- Model inference under `torch.no_grad()`.
- Calibrated class probabilities for `INFO`, `WARNING`, and `ERROR`.

---

## 5. Common PyTorch Traps & Troubleshooting

| Error | Root Cause | Solution |
| :--- | :--- | :--- |
| `RuntimeError: Expected all tensors to be on the same device` | Model is on GPU while input tensor is on CPU (or vice versa). | Ensure `model.to(device)` and `batch_x.to(device)` are called. |
| `RuntimeError: Expected target size [N], got [N, C]` | Passed one-hot vector to `nn.CrossEntropyLoss`. | Pass 1D class indices with `dtype=torch.long`: `torch.argmax(targets, dim=1)`. |
| `RuntimeError: mat1 and mat2 shapes cannot be multiplied` | Dimension mismatch in `nn.Linear(in_features, out_features)`. | Check that previous layer's output matches next layer's input. |
| Loss explodes or fails to decrease | Forgot to call `optimizer.zero_grad()`. | Place `optimizer.zero_grad()` at the start of every training iteration. |
| Model behaves erratically during inference | Forgot `model.eval()`. | Call `model.eval()` before validation to freeze Dropout and BatchNorm. |

---

## 6. Relevance to AutoOps AI Integration

While Phase 3 introduced classical Scikit-Learn classifiers for simple word-count statistics, PyTorch forms the core engine for next-generation telemetry intelligence:
1. **Sequential Deep Learning (RNNs / LSTMs):** Capturing temporal chains of log events to detect latent cascading failures before outages occur.
2. **Transformers & Self-Attention:** Encoding multi-line stack traces and exception logs to pinpoint buggy lines of source code.
3. **Real-Time Streaming Anomaly Detection:** Leveraging PyTorch's C++ / LibTorch runtime to process thousands of incoming server logs per second with sub-millisecond inference latency.
