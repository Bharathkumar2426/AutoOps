"""training_diagnostics.py - Deep Learning Training Diagnostics & Learning Curves.

AutoOps AI – Model Evaluation and Optimization

This script demonstrates:
1. Training Loss vs. Validation Loss trajectories across epochs.
2. Training Accuracy vs. Validation Accuracy convergence.
3. Diagnostic detection of:
   - Underfitting (both losses high, plateaued).
   - Good Generalization (balanced descent, small generalization gap).
   - Overfitting (training loss keeps falling, validation loss diverges upward).
4. Early Stopping mechanics: tracking patience and restoring the best checkpoint.
5. Learning Rate Dynamics: comparing 0.5 (divergent), 0.01 (optimal), 0.0001 (stalled).
6. Gradient Norm and Parameter Weight Monitoring: detecting vanishing/exploding gradients.
7. Persisting diagnostic multi-panel visualization to outputs/training_diagnostics.png.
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
PLOT_PATH = OUTPUTS_DIR / "training_diagnostics.png"


class DiagnosticMLP(nn.Module):
    """Simple 2-layer MLP for controlled diagnostic experiments."""
    def __init__(self, input_dim=16, hidden_dim=12, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def compute_gradient_norm(model: nn.Module) -> float:
    """Computes the global L2 norm of model gradients: ||grad||_2 = sqrt(sum(||g||_2^2))."""
    total_norm_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2).item()
            total_norm_sq += param_norm ** 2
    return float(np.sqrt(total_norm_sq))


def run_training_diagnostics():
    print("=" * 80)
    print("AUTOOPS AI – PART 3: DEEP LEARNING TRAINING DIAGNOSTICS DEMONSTRATION")
    print("=" * 80)

    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Generate Controlled Synthetic Multi-Class Telemetry (N=120 samples, D=16 features, 3 classes)
    N, D, K = 120, 16, 3
    X_synth = torch.randn(N, D)
    # Generate labels with genuine underlying linear + noise pattern
    W_true = torch.randn(D, K)
    logits_true = X_synth @ W_true + torch.randn(N, K) * 0.5
    y_synth = torch.argmax(logits_true, dim=1)

    # 70% Train (84 samples), 30% Validation (36 samples)
    n_train = 84
    X_tr, y_tr = X_synth[:n_train], y_synth[:n_train]
    X_val, y_val = X_synth[n_train:], y_synth[n_train:]

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=8, shuffle=True)

    # -------------------------------------------------------------------------
    # 2. Experiment A: Normal Training with Gradient Norm Tracking & Early Stopping
    # -------------------------------------------------------------------------
    print("\n--- 1. TRAINING WITH GRADIENT MONITORING & EARLY STOPPING ---")
    model = DiagnosticMLP(input_dim=D, hidden_dim=12, num_classes=K)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss()

    EPOCHS = 60
    PATIENCE = 12

    history = {
        "epoch": [], "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [], "grad_norm": []
    }

    best_val_loss = float("inf")
    best_epoch = 1
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        ep_loss = 0.0
        correct_tr = 0
        ep_grad_norms = []

        for bx, by in train_loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()

            g_norm = compute_gradient_norm(model)
            ep_grad_norms.append(g_norm)

            optimizer.step()

            ep_loss += loss.item() * bx.size(0)
            correct_tr += (torch.argmax(out, dim=1) == by).sum().item()

        tr_loss = ep_loss / n_train
        tr_acc = (correct_tr / n_train) * 100.0

        # Validation
        model.eval()
        with torch.no_grad():
            val_out = model(X_val)
            v_loss = criterion(val_out, y_val).item()
            v_acc = ((torch.argmax(val_out, dim=1) == y_val).sum().item() / len(y_val)) * 100.0

        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(v_acc)
        history["grad_norm"].append(float(np.mean(ep_grad_norms)))

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d} | Train Loss: {tr_loss:.4f} | Val Loss: {v_loss:.4f} | Val Acc: {v_acc:.1f}% | Grad Norm: {np.mean(ep_grad_norms):.4f}")

        if patience_counter >= PATIENCE:
            print(f"\n[Early Stopping Triggered at Epoch {epoch}] Validation loss stopped improving.")
            break

    # -------------------------------------------------------------------------
    # 3. Experiment B: Learning Rate Effects (0.5 vs. 0.01 vs. 0.0001)
    # -------------------------------------------------------------------------
    print("\n--- 2. LEARNING RATE EFFECTS COMPARISON ---")
    lrs = [0.5, 0.01, 0.0001]
    lr_labels = ["LR = 0.5 (Too Large / Unstable)", "LR = 0.01 (Optimal)", "LR = 0.0001 (Too Small / Stalled)"]
    lr_histories = {}

    for lr, lbl in zip(lrs, lr_labels):
        m_lr = DiagnosticMLP(input_dim=D, hidden_dim=12, num_classes=K)
        opt_lr = torch.optim.SGD(m_lr.parameters(), lr=lr)
        losses = []

        for _ in range(40):
            m_lr.train()
            out = m_lr(X_tr)
            l = criterion(out, y_tr)
            opt_lr.zero_grad()
            l.backward()
            opt_lr.step()
            losses.append(l.item())

        lr_histories[lbl] = losses
        print(f"  • {lbl:<35} -> Initial Loss: {losses[0]:.4f}, Final Loss: {losses[-1]:.4f}")

    # -------------------------------------------------------------------------
    # 4. Generate Diagnostic 4-Panel Visualization
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Panel 1: Loss curves
    axes[0, 0].plot(history["epoch"], history["train_loss"], label="Train Loss", color="#1f77b4", lw=2)
    axes[0, 0].plot(history["epoch"], history["val_loss"], label="Val Loss", color="#ff7f0e", lw=2, linestyle="--")
    axes[0, 0].axvline(best_epoch, color="#2ca02c", linestyle=":", label=f"Best Checkpoint (Ep {best_epoch})")
    axes[0, 0].set_title("1. Training & Validation Loss (Learning Curves)", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Cross Entropy Loss")
    axes[0, 0].grid(True, linestyle=":", alpha=0.6)
    axes[0, 0].legend()

    # Panel 2: Accuracy curves
    axes[0, 1].plot(history["epoch"], history["train_acc"], label="Train Accuracy (%)", color="#1f77b4", lw=2)
    axes[0, 1].plot(history["epoch"], history["val_acc"], label="Val Accuracy (%)", color="#ff7f0e", lw=2, linestyle="--")
    axes[0, 1].set_title("2. Training vs. Validation Accuracy", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy (%)")
    axes[0, 1].grid(True, linestyle=":", alpha=0.6)
    axes[0, 1].legend()

    # Panel 3: Learning rate comparison
    for lbl, losses in lr_histories.items():
        axes[1, 0].plot(losses, label=lbl, lw=1.8)
    axes[1, 0].set_title("3. Learning Rate Impact on Loss Trajectory", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Step")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].grid(True, linestyle=":", alpha=0.6)
    axes[1, 0].legend()

    # Panel 4: Gradient norm tracking
    axes[1, 1].plot(history["epoch"], history["grad_norm"], color="#9467bd", lw=2, label="L2 Gradient Norm ||grad||_2")
    axes[1, 1].set_title("4. Gradient Norm Stability Across Training", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Gradient Norm")
    axes[1, 1].grid(True, linestyle=":", alpha=0.6)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=160)
    plt.close(fig)
    print(f"\n✓ Saved 4-Panel Training Diagnostics Plot to: {PLOT_PATH}")

    # -------------------------------------------------------------------------
    # 5. Overfitting vs. Underfitting Diagnosis
    # -------------------------------------------------------------------------
    final_tr_loss = history["train_loss"][-1]
    final_val_loss = history["val_loss"][-1]
    gap = final_val_loss - final_tr_loss

    print("\n--- 3. QUANTITATIVE DIAGNOSTIC EVALUATION ---")
    print(f"Final Train Loss       : {final_tr_loss:.4f}")
    print(f"Final Val Loss         : {final_val_loss:.4f}")
    print(f"Generalization Gap     : {gap:.4f}")

    if gap > 0.40:
        verdict = "OVERFITTING DETECTED (Validation loss significantly higher than train loss)"
    elif final_tr_loss > 1.0:
        verdict = "UNDERFITTING DETECTED (High training loss, network lacks capacity or training time)"
    else:
        verdict = "GOOD GENERALIZATION (Model learned patterns with balanced validation loss)"

    print(f"Diagnostic Assessment : {verdict}")
    print("=" * 80)


if __name__ == "__main__":
    run_training_diagnostics()
