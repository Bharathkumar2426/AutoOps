"""train_lstm.py - Training Pipeline for PyTorch LSTM Log Classifier.

AutoOps AI – Sequence Learning: Training & Validation Pipeline

This module implements:
1. Loading the partitioned sequence dataset:
   - 25 Training samples (vocabulary fitted strictly on this split).
   - 6 Validation samples (strictly isolated for early stopping).
   - 8 Held-out test samples (quarantined until final evaluation).
2. Model Initialization: LogClassifierLSTM(vocab_size, embedding_dim=32, hidden_dim=24).
3. Optimization:
   - nn.CrossEntropyLoss().
   - torch.optim.AdamW(lr=0.010, weight_decay=0.01) with gradient clipping (max_norm=1.0).
4. Early Stopping:
   - Monitors validation loss with patience=18.
   - Restores and saves the best model state dict to outputs/lstm_log_classifier.pt.
5. Learning Curves:
   - Tracks Train Loss, Val Loss, Train Accuracy, and Val Accuracy per epoch.
   - Generates diagnostic curves saved to outputs/lstm_training_curves.png.
"""

from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sequence_pipeline import prepare_log_sequences, OUTPUTS_DIR, VOCAB_PATH
from lstm_model import LogClassifierLSTM

CHECKPOINT_PATH = OUTPUTS_DIR / "lstm_log_classifier.pt"
CURVES_PLOT_PATH = OUTPUTS_DIR / "lstm_training_curves.png"
HISTORY_PATH = OUTPUTS_DIR / "lstm_training_history.json"

# Deterministic seed for reproducible experimentation
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def train_lstm_classifier():
    print("=" * 80)
    print("AUTOOPS AI – PYTORCH LSTM LOG CLASSIFIER TRAINING PIPELINE")
    print("=" * 80)

    # ---------------------------------------------------------------------------
    # 1. Data Loading & Sequence Pipeline Preparation
    # ---------------------------------------------------------------------------
    print("\n--- 1. DATA PREPARATION ---")
    pipeline, train_loader, val_loader, test_loader, test_tuple, train_tuple, val_tuple = prepare_log_sequences(
        batch_size=8,
        max_len=12,
        random_state=SEED
    )
    # Persist vocabulary artifact
    pipeline.save(VOCAB_PATH)

    vocab_size = len(pipeline.vocab)
    print(f"Training Partition   : {len(train_loader.dataset)} samples (Vocabulary fit strictly here)")
    print(f"Validation Partition : {len(val_loader.dataset)} samples (Quarantined for early stopping)")
    print(f"Held-Out Test Set    : {len(test_loader.dataset)} samples (Quarantined until evaluation)")
    print(f"Vocabulary Size      : {vocab_size} tokens (<PAD>=0, <UNK>=1)")
    print(f"Max Sequence Length  : {pipeline.max_len} tokens")

    # ---------------------------------------------------------------------------
    # 2. Model, Loss, and Optimizer Initialization
    # ---------------------------------------------------------------------------
    print("\n--- 2. INITIALIZING LSTM MODEL & OPTIMIZER ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device     : {device.type.upper()}")

    EMBEDDING_DIM = 32
    HIDDEN_DIM = 24
    NUM_CLASSES = 3
    DROPOUT_P = 0.30

    model = LogClassifierLSTM(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_classes=NUM_CLASSES,
        dropout_p=DROPOUT_P,
        padding_idx=0
    ).to(device)

    param_counts = model.count_parameters()
    print(f"Model Architecture   : Embedding({vocab_size}, {EMBEDDING_DIM}) -> LSTM({EMBEDDING_DIM}, {HIDDEN_DIM}) -> Dropout({DROPOUT_P}) -> Linear({HIDDEN_DIM}, {NUM_CLASSES})")
    print(f"Total Parameters     : {param_counts['total']:,}")
    print(f"Trainable Parameters : {param_counts['trainable']:,}")

    criterion = nn.CrossEntropyLoss()
    LEARNING_RATE = 0.010
    WEIGHT_DECAY = 0.01
    MAX_GRAD_NORM = 1.0

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    print(f"Optimizer            : AdamW (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY}, grad_clip={MAX_GRAD_NORM})")
    print(f"Loss Criterion       : nn.CrossEntropyLoss()")

    # ---------------------------------------------------------------------------
    # 3. Epoch-Based Training & Validation Loop with Early Stopping
    # ---------------------------------------------------------------------------
    EPOCHS = 80
    PATIENCE = 18

    print(f"\n--- 3. EXECUTING TRAINING LOOP (MAX {EPOCHS} EPOCHS, PATIENCE {PATIENCE}) ---")
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None
    best_epoch = 1

    for epoch in range(1, EPOCHS + 1):
        # --- TRAINING PHASE ---
        model.train()
        running_train_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()

            # Gradient clipping to prevent exploding gradients in recurrent weights
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
            optimizer.step()

            running_train_loss += loss.item() * batch_x.size(0)
            preds = torch.argmax(logits, dim=1)
            correct_train += (preds == batch_y).sum().item()
            total_train += batch_x.size(0)

        ep_tr_loss = running_train_loss / total_train
        ep_tr_acc = (correct_train / total_train) * 100.0

        # --- VALIDATION PHASE ---
        model.eval()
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
        ep_val_acc = (correct_val / total_val) * 100.0

        history["epoch"].append(epoch)
        history["train_loss"].append(ep_tr_loss)
        history["val_loss"].append(ep_val_loss)
        history["train_acc"].append(ep_tr_acc)
        history["val_acc"].append(ep_val_acc)

        # Print progress every 5 epochs or upon improvement
        improved = ep_val_loss < best_val_loss
        if epoch % 5 == 0 or improved or epoch == 1:
            tag = " [BEST CHECKPOINT]" if improved else ""
            print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {ep_tr_loss:.4f} (Acc: {ep_tr_acc:5.1f}%) | Val Loss: {ep_val_loss:.4f} (Acc: {ep_val_acc:5.1f}%){tag}")

        # Check Early Stopping condition
        if improved:
            best_val_loss = ep_val_loss
            best_epoch = epoch
            patience_counter = 0
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\n[Early Stopping Triggered] Validation loss did not improve for {PATIENCE} consecutive epochs.")
                break

    # ---------------------------------------------------------------------------
    # 4. Save Best Model Checkpoint & Training Diagnostics
    # ---------------------------------------------------------------------------
    print("\n--- 4. SAVING BEST CHECKPOINT & LEARNING CURVES ---")
    if best_model_state is not None:
        torch.save(best_model_state, CHECKPOINT_PATH)
        print(f"✓ Saved Best Model Checkpoint from Epoch {best_epoch} (Val Loss: {best_val_loss:.4f}) to:")
        print(f"  {CHECKPOINT_PATH} ({CHECKPOINT_PATH.stat().st_size:,} bytes)")

    # Save history json
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"✓ Saved metrics history to: {HISTORY_PATH}")

    # Generate Learning Curves Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(history["epoch"], history["train_loss"], label="Train Loss", color="#1f77b4", lw=2)
    ax1.plot(history["epoch"], history["val_loss"], label="Val Loss", color="#ff7f0e", lw=2, linestyle="--")
    ax1.axvline(best_epoch, color="#2ca02c", linestyle=":", label=f"Best Epoch ({best_epoch})")
    ax1.set_title("LSTM Loss Dynamics (CrossEntropyLoss)", fontsize=12)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    ax2.plot(history["epoch"], history["train_acc"], label="Train Acc", color="#1f77b4", lw=2)
    ax2.plot(history["epoch"], history["val_acc"], label="Val Acc", color="#ff7f0e", lw=2, linestyle="--")
    ax2.axvline(best_epoch, color="#2ca02c", linestyle=":", label=f"Best Epoch ({best_epoch})")
    ax2.set_title("LSTM Accuracy Dynamics (%)", fontsize=12)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(CURVES_PLOT_PATH, dpi=160)
    plt.close(fig)
    print(f"✓ Saved Learning Curves diagnostic plot to: {CURVES_PLOT_PATH}")

    print("\n" + "=" * 80)
    print("LSTM TRAINING PIPELINE COMPLETE: Best checkpoint ready for evaluation.")
    print("=" * 80)


if __name__ == "__main__":
    train_lstm_classifier()
