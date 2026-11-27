"""training_pipeline.py - Complete PyTorch Model Training & Evaluation Pipeline.

AutoOps AI – Deep Learning: PyTorch Fundamentals

This script demonstrates:
1. End-to-end standard PyTorch training and validation pipeline:
   - Preparing a structured 180-sample log dataset across 3 classes (INFO, WARNING, ERROR).
   - Splitting into 80% Training and 20% Validation subsets.
   - Wrapping tensors into PyTorch TensorDataset and DataLoader (batching & shuffling).
2. Constructing an MLP using torch.nn.Module.
3. Defining nn.CrossEntropyLoss and torch.optim.Adam.
4. The 5-step PyTorch training loop:
   1. optimizer.zero_grad()
   2. outputs = model(inputs)
   3. loss = criterion(outputs, targets)
   4. loss.backward()
   5. optimizer.step()
5. Validation loop using model.eval() and torch.no_grad().
6. Tracking loss & accuracy history and saving visual curves to outputs/pytorch_training_history.png.
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Fixed seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

CLASSES = ["INFO", "WARNING", "ERROR"]

print("=" * 75)
print("AUTOOPS AI – PYTORCH COMPLETE TRAINING PIPELINE")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Dataset Generation: 180-Sample Log Telemetry Dataset
# ---------------------------------------------------------------------------
print("\n--- 1. DATASET PREPARATION & DATALOADERS ---")

def generate_log_dataset(samples_per_class=60):
    # Features: [error_density, warning_density, latency_s, memory_ratio, retries, length_norm]
    info_x = np.column_stack([
        np.random.exponential(0.05, samples_per_class),
        np.random.exponential(0.05, samples_per_class),
        np.random.uniform(0.05, 0.40, samples_per_class),
        np.random.uniform(0.20, 0.50, samples_per_class),
        np.zeros(samples_per_class),
        np.random.uniform(0.3, 0.7, samples_per_class)
    ])
    info_y = np.zeros(samples_per_class, dtype=np.int64)

    warn_x = np.column_stack([
        np.random.exponential(0.15, samples_per_class),
        np.random.uniform(1.0, 3.5, samples_per_class),
        np.random.uniform(0.8, 3.5, samples_per_class),
        np.random.uniform(0.70, 0.92, samples_per_class),
        np.random.poisson(1.2, samples_per_class),
        np.random.uniform(0.5, 0.9, samples_per_class)
    ])
    warn_y = np.ones(samples_per_class, dtype=np.int64)

    err_x = np.column_stack([
        np.random.uniform(1.5, 5.0, samples_per_class),
        np.random.exponential(0.2, samples_per_class),
        np.random.uniform(3.0, 10.0, samples_per_class),
        np.random.uniform(0.85, 0.99, samples_per_class),
        np.random.poisson(3.5, samples_per_class),
        np.random.uniform(0.6, 1.0, samples_per_class)
    ])
    err_y = np.full(samples_per_class, 2, dtype=np.int64)

    X_all = np.vstack([info_x, warn_x, err_x])
    y_all = np.concatenate([info_y, warn_y, err_y])

    # Shuffle dataset
    p = np.random.permutation(len(y_all))
    return X_all[p], y_all[p]

X_raw, y_raw = generate_log_dataset(samples_per_class=60)
N_TOTAL = len(y_raw)

# Standardize features (Zero Mean, Unit Variance)
X_mean = np.mean(X_raw, axis=0)
X_std = np.std(X_raw, axis=0) + 1e-8
X_norm = (X_raw - X_mean) / X_std

# Convert to PyTorch Tensors
X_tensor = torch.tensor(X_norm, dtype=torch.float32)
y_tensor = torch.tensor(y_raw, dtype=torch.long)

# 80/20 Train / Validation split
split_idx = int(0.80 * N_TOTAL)
X_train, X_val = X_tensor[:split_idx], X_tensor[split_idx:]
y_train, y_val = y_tensor[:split_idx], y_tensor[split_idx:]

# PyTorch DataLoaders
train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

BATCH_SIZE = 24
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Total Dataset   : {N_TOTAL} log records")
print(f"Training set    : {len(X_train)} samples across {len(train_loader)} batches (batch_size={BATCH_SIZE})")
print(f"Validation set  : {len(X_val)} samples across {len(val_loader)} batches")

# ---------------------------------------------------------------------------
# 2. PyTorch Model Definition
# ---------------------------------------------------------------------------
print("\n--- 2. MODEL DEFINITION ---")

class PyTorchLogClassifier(nn.Module):
    def __init__(self, input_dim=6, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(p=0.20),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, num_classes)
        )
        
    def forward(self, x):
        return self.network(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PyTorchLogClassifier(input_dim=6, num_classes=3).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=1e-4)

print(f"Active Device: {device.type.upper()}")
print(f"Model Architecture:\n{model}")

# ---------------------------------------------------------------------------
# 3. Training & Validation Loop
# ---------------------------------------------------------------------------
EPOCHS = 60
print(f"\n--- 3. EXECUTING TRAINING LOOP ({EPOCHS} EPOCHS) ---")

history = {
    "train_loss": [], "val_loss": [],
    "train_acc": [], "val_acc": []
}

for epoch in range(1, EPOCHS + 1):
    # --- TRAINING PHASE ---
    model.train()  # Activates Dropout
    running_train_loss = 0.0
    correct_train = 0
    total_train = 0
    
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        
        # 1. Zero previous gradients
        optimizer.zero_grad()
        
        # 2. Forward pass
        logits = model(batch_x)
        
        # 3. Compute loss
        loss = criterion(logits, batch_y)
        
        # 4. Backward pass (Autograd)
        loss.backward()
        
        # 5. Optimizer parameter update
        optimizer.step()
        
        running_train_loss += loss.item() * batch_x.size(0)
        preds = torch.argmax(logits, dim=1)
        correct_train += (preds == batch_y).sum().item()
        total_train += batch_x.size(0)
        
    epoch_train_loss = running_train_loss / total_train
    epoch_train_acc = (correct_train / total_train) * 100
    
    # --- VALIDATION PHASE ---
    model.eval()  # Deactivates Dropout
    running_val_loss = 0.0
    correct_val = 0
    total_val = 0
    
    with torch.no_grad():  # Disables gradient computation graph
        for val_x, val_y in val_loader:
            val_x, val_y = val_x.to(device), val_y.to(device)
            val_logits = model(val_x)
            val_loss = criterion(val_logits, val_y)
            
            running_val_loss += val_loss.item() * val_x.size(0)
            val_preds = torch.argmax(val_logits, dim=1)
            correct_val += (val_preds == val_y).sum().item()
            total_val += val_x.size(0)
            
    epoch_val_loss = running_val_loss / total_val
    epoch_val_acc = (correct_val / total_val) * 100
    
    history["train_loss"].append(epoch_train_loss)
    history["val_loss"].append(epoch_val_loss)
    history["train_acc"].append(epoch_train_acc)
    history["val_acc"].append(epoch_val_acc)
    
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:2d}/{EPOCHS} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Train Acc: {epoch_train_acc:5.1f}% | Val Acc: {epoch_val_acc:5.1f}%")

print(f"\nFinal Validation Accuracy: {history['val_acc'][-1]:.2f}%")
print("Important Note: Performance reflects an educational dataset; not claimed as production-level.")

# ---------------------------------------------------------------------------
# 4. Generating Visual Training History
# ---------------------------------------------------------------------------
print("\n--- 4. GENERATING VISUAL TRAINING HISTORY ---")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))
fig.suptitle("AutoOps AI – PyTorch Model Training History", fontsize=14, fontweight="bold")

epochs_range = range(1, EPOCHS + 1)

# Left: Loss Curves
ax1.plot(epochs_range, history["train_loss"], "b-", label="Train Loss", linewidth=2.2)
ax1.plot(epochs_range, history["val_loss"], "r--", label="Val Loss", linewidth=2.2)
ax1.set_title("Cross-Entropy Loss vs. Epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Right: Accuracy Curves
ax2.plot(epochs_range, history["train_acc"], "b-", label="Train Accuracy", linewidth=2.2)
ax2.plot(epochs_range, history["val_acc"], "r--", label="Val Accuracy", linewidth=2.2)
ax2.set_title("Classification Accuracy (%) vs. Epochs")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.set_ylim(40, 105)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = OUTPUTS_DIR / "pytorch_training_history.png"
plt.savefig(plot_path, dpi=160)
plt.close(fig)

print(f"Chart saved successfully to: {plot_path}")
print("\n" + "=" * 75)
print("MODULE COMPLETE: Complete PyTorch training pipeline verified.")
print("=" * 75)
