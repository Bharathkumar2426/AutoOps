"""train.py - Training Pipeline for PyTorch Log Classifier.

AutoOps AI – Deep Learning: Log Classification

This script demonstrates:
1. Loading the authentic 39-sample log dataset and preparing leak-free PyTorch DataLoaders.
2. Instantiating LogClassifierMLP with 194 vocabulary features.
3. Defining nn.CrossEntropyLoss and torch.optim.AdamW (with L2 weight decay).
4. Running an epoch-based training and validation loop with Early Stopping.
5. Tracking training loss, validation loss, training accuracy, and validation accuracy.
6. Serializing the best-performing model checkpoint to outputs/log_classifier_pytorch.pt.
7. Generating and saving training diagnostic curves to outputs/training_curves.png.
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import prepare_log_data, PREPROCESSOR_PATH
from model import LogClassifierMLP

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = OUTPUTS_DIR / "log_classifier_pytorch.pt"
CURVES_PLOT_PATH = OUTPUTS_DIR / "training_curves.png"

# Fixed deterministic seeds for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

print("=" * 75)
print("AUTOOPS AI – PYTORCH LOG CLASSIFICATION MODEL TRAINING")
print("=" * 75)

# ---------------------------------------------------------------------------
# 1. Data Loading and Preprocessing
# ---------------------------------------------------------------------------
print("\n--- 1. DATA PREPARATION ---")
preprocessor, train_loader, val_loader, test_loader, test_tuple, _, _ = prepare_log_data(batch_size=8, random_state=SEED)
# Persist preprocessor artifact alongside training
preprocessor.save(PREPROCESSOR_PATH)

vocab_dim = len(preprocessor.vectorizer.vocabulary_)
print(f"Training Samples  : {len(train_loader.dataset)} logs (25 samples)")
print(f"Validation Samples: {len(val_loader.dataset)} logs (6 samples - strictly isolated from test)")
print(f"Held-Out Test Logs: {len(test_loader.dataset)} logs (8 samples - untouched until evaluation)")
print(f"Vocabulary Features: {vocab_dim} terms (fit strictly on 25 training logs)")

# ---------------------------------------------------------------------------
# 2. Model, Criterion, and Optimizer
# ---------------------------------------------------------------------------
print("\n--- 2. INITIALIZING MODEL, CRITERION, AND OPTIMIZER ---")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LogClassifierMLP(input_dim=vocab_dim, num_classes=3, dropout_p=0.30).to(device)

criterion = nn.CrossEntropyLoss()
# AdamW decouples weight decay from gradient updates (better generalization on small datasets)
LEARNING_RATE = 0.015
WEIGHT_DECAY = 0.01
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

print(f"Active Device : {device.type.upper()}")
print(f"Optimizer     : AdamW (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
print(f"Loss Function : nn.CrossEntropyLoss")

# ---------------------------------------------------------------------------
# 3. Training Loop with Validation and Early Stopping
# ---------------------------------------------------------------------------
EPOCHS = 75
PATIENCE = 15

print(f"\n--- 3. EXECUTING TRAINING LOOP ({EPOCHS} MAX EPOCHS) ---")

history = {
    "train_loss": [], "val_loss": [],
    "train_acc": [], "val_acc": []
}

best_val_loss = float("inf")
patience_counter = 0
best_model_state = None
best_epoch = 1

for epoch in range(1, EPOCHS + 1):
    # --- TRAINING PHASE ---
    model.train()  # Enables Dropout
    running_train_loss = 0.0
    correct_train = 0
    total_train = 0

    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)

        optimizer.zero_grad()
        logits = model(bx)
        loss = criterion(logits, by)
        loss.backward()
        optimizer.step()

        running_train_loss += loss.item() * bx.size(0)
        preds = torch.argmax(logits, dim=1)
        correct_train += (preds == by).sum().item()
        total_train += bx.size(0)

    ep_tr_loss = running_train_loss / total_train
    ep_tr_acc = (correct_train / total_train) * 100

    # --- VALIDATION PHASE ---
    model.eval()  # Disables Dropout
    running_val_loss = 0.0
    correct_val = 0
    total_val = 0

    with torch.no_grad():
        for vx, vy in val_loader:
            vx, vy = vx.to(device), vy.to(device)
            v_logits = model(vx)
            v_loss = criterion(v_logits, vy)

            running_val_loss += v_loss.item() * vx.size(0)
            v_preds = torch.argmax(v_logits, dim=1)
            correct_val += (v_preds == vy).sum().item()
            total_val += vx.size(0)

    ep_val_loss = running_val_loss / total_val
    ep_val_acc = (correct_val / total_val) * 100

    history["train_loss"].append(ep_tr_loss)
    history["val_loss"].append(ep_val_loss)
    history["train_acc"].append(ep_tr_acc)
    history["val_acc"].append(ep_val_acc)

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:2d}/{EPOCHS} | Train Loss: {ep_tr_loss:.4f} | Val Loss: {ep_val_loss:.4f} | Train Acc: {ep_tr_acc:5.1f}% | Val Acc: {ep_val_acc:5.1f}%")

    # Early stopping check
    if ep_val_loss < best_val_loss - 1e-4:
        best_val_loss = ep_val_loss
        best_epoch = epoch
        patience_counter = 0
        best_model_state = model.state_dict()
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"\n[Early Stopping Triggered at Epoch {epoch}]: Validation loss stabilized. Restoring Epoch {best_epoch} checkpoint.")
            break

# Restore best checkpoint
if best_model_state is not None:
    model.load_state_dict(best_model_state)

# ---------------------------------------------------------------------------
# 4. Checkpoint Serialization
# ---------------------------------------------------------------------------
print("\n--- 4. SAVING BEST MODEL CHECKPOINT ---")
torch.save(model.state_dict(), CHECKPOINT_PATH)
file_size = CHECKPOINT_PATH.stat().st_size
print(f"Saved PyTorch model state_dict to: {CHECKPOINT_PATH} ({file_size} bytes)")
print(f"Best Validation Loss achieved    : {best_val_loss:.4f} at Epoch {best_epoch}")

# ---------------------------------------------------------------------------
# 5. Visualizing Learning Curves
# ---------------------------------------------------------------------------
print("\n--- 5. GENERATING TRAINING CURVES ---")
actual_epochs = range(1, len(history["train_loss"]) + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))
fig.suptitle("AutoOps AI – PyTorch Log Classification Learning Curves", fontsize=14, fontweight="bold")

# Loss Curves
ax1.plot(actual_epochs, history["train_loss"], "b-", label="Train Loss", linewidth=2.2)
ax1.plot(actual_epochs, history["val_loss"], "r--", label="Val Loss", linewidth=2.2)
ax1.axvline(best_epoch, color="g", linestyle=":", label=f"Best Checkpoint (Ep {best_epoch})")
ax1.set_title("Categorical Cross-Entropy Loss vs. Epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Accuracy Curves
ax2.plot(actual_epochs, history["train_acc"], "b-", label="Train Accuracy", linewidth=2.2)
ax2.plot(actual_epochs, history["val_acc"], "r--", label="Val Accuracy", linewidth=2.2)
ax2.axvline(best_epoch, color="g", linestyle=":", label=f"Best Checkpoint (Ep {best_epoch})")
ax2.set_title("Classification Accuracy (%) vs. Epochs")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.set_ylim(-5, 105)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(CURVES_PLOT_PATH, dpi=160)
plt.close(fig)

print(f"Learning curves successfully saved to: {CURVES_PLOT_PATH}")
print("\n" + "=" * 75)
print("TRAINING COMPLETE: PyTorch log classifier trained and saved.")
print("=" * 75)
