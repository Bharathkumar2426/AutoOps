"""train_autoencoder.py - Unsupervised Training Pipeline for Log Autoencoder.

AutoOps AI – Phase 4.6: Anomaly Detection Using Autoencoders

This module implements:
1. Training strictly on the 9 normal operational logs ('INFO') in continuous projection space (D=32).
2. Out-of-fold (OOF) cross-validation (3-fold) on the 9 normal training logs to establish
   unbiased normal reconstruction error baseline statistics without using validation/test anomalies.
3. Full training on all 9 normal logs with early stopping monitored on the 2 normal validation logs.
4. Calculation and persistence of the normal latent bottleneck centroid mu_z.
5. Saving checkpoint payload with metadata (architecture dims, latent centroid, OOF stats).
6. Plotting training vs. validation reconstruction loss learning curves.
"""

from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from anomaly_pipeline import prepare_anomaly_datasets, OUTPUTS_DIR
from autoencoder_model import LogAutoencoder

CHECKPOINT_PATH = OUTPUTS_DIR / "log_autoencoder.pt"
CURVES_PLOT_PATH = OUTPUTS_DIR / "reconstruction_curves.png"
HISTORY_PATH = OUTPUTS_DIR / "autoencoder_training_history.json"

# Fixed deterministic seeds
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def compute_oof_normal_baseline(X_norm_train: torch.Tensor, device: torch.device, input_dim: int) -> dict:
    """
    Computes out-of-fold reconstruction errors on the 9 normal training samples
    using 3-fold cross-validation. This prevents overfitted training errors from
    biasing the threshold selection. Controlled seeds ensure 100% reproducibility.
    """
    print("\n--- 2. COMPUTING OUT-OF-FOLD (OOF) NORMAL BASELINE STATS ---")
    kf = KFold(n_splits=3, shuffle=True, random_state=SEED)
    oof_errors = np.zeros(len(X_norm_train))

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_norm_train)):
        fold_train_x = X_norm_train[train_idx].to(device)
        fold_val_x = X_norm_train[val_idx].to(device)

        # Deterministic fold initialization
        torch.manual_seed(SEED + fold * 10)
        fold_model = LogAutoencoder(input_dim=input_dim, hidden_dim=20, latent_dim=8, dropout_p=0.0).to(device)
        fold_optimizer = torch.optim.AdamW(fold_model.parameters(), lr=0.008, weight_decay=1e-3)
        fold_criterion = nn.MSELoss()

        fold_dataset = TensorDataset(fold_train_x, fold_train_x)
        fold_gen = torch.Generator().manual_seed(SEED + fold * 10)
        fold_loader = DataLoader(fold_dataset, batch_size=4, shuffle=True, generator=fold_gen)

        for _ in range(80):
            fold_model.train()
            for bx, _ in fold_loader:
                fold_optimizer.zero_grad()
                out = fold_model(bx)
                loss = fold_criterion(out, bx)
                loss.backward()
                fold_optimizer.step()

        fold_model.eval()
        with torch.no_grad():
            fold_val_hat = fold_model(fold_val_x)
            mse_vals = torch.mean((fold_val_x - fold_val_hat) ** 2, dim=1).cpu().numpy()
            oof_errors[val_idx] = mse_vals

    oof_mean = float(np.mean(oof_errors))
    oof_std = float(np.std(oof_errors))
    oof_max = float(np.max(oof_errors))

    print(f"OOF Normal Errors (9 samples) : {[round(float(e), 6) for e in oof_errors]}")
    print(f"OOF Mean Reconstruction MSE   : {oof_mean:.6f}")
    print(f"OOF Std Dev Reconstruction MSE: {oof_std:.6f}")
    print(f"OOF Max Reconstruction MSE    : {oof_max:.6f}")

    return {
        "oof_errors": [float(e) for e in oof_errors],
        "oof_mean_mse": oof_mean,
        "oof_std_mse": oof_std,
        "oof_max_mse": oof_max
    }


def train_autoencoder():
    print("=" * 80)
    print("AUTOOPS AI – UNSUPERVISED LOG AUTOENCODER TRAINING")
    print("=" * 80)

    # Enforce deterministic RNG state across all libraries
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # 1. Prepare Leak-Free Datasets
    print("\n--- 1. PREPARING CONTINUOUS NORMAL DATASETS ---")
    projector, train_loader, val_loader, eval_data = prepare_anomaly_datasets(batch_size=4, random_state=SEED)

    input_dim = eval_data["projection_dim"]
    X_norm_train = eval_data["norm_train_tensor"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Normal Training Logs   : {len(train_loader.dataset)} samples")
    print(f"Normal Validation Logs : {len(val_loader.dataset)} samples (Reconstruction early stopping)")
    print(f"Feature Dimension      : {input_dim} continuous coordinates")
    print(f"Execution Device       : {device.type.upper()}")

    # 2. OOF Baseline Calculation
    oof_stats = compute_oof_normal_baseline(X_norm_train, device, input_dim)

    # 3. Model Initialization (Reset seed for deterministic weight initialization)
    print("\n--- 3. INITIALIZING FULL AUTOENCODER MODEL ---")
    torch.manual_seed(SEED)
    HIDDEN_DIM = 20
    LATENT_DIM = 8
    DROPOUT_P = 0.10

    model = LogAutoencoder(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        dropout_p=DROPOUT_P
    ).to(device)

    params = model.count_parameters()
    print(f"Architecture           : Linear({input_dim}, {HIDDEN_DIM}) -> Bottleneck({LATENT_DIM}) -> Linear({HIDDEN_DIM}, {input_dim})")
    print(f"Total Parameters       : {params['total']:,}")
    print(f"Compression Ratio      : {input_dim / LATENT_DIM:.1f}x reduction through latent bottleneck")

    criterion = nn.MSELoss()
    LEARNING_RATE = 0.008
    WEIGHT_DECAY = 1e-3

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    print(f"Optimizer              : AdamW (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
    print(f"Reconstruction Loss    : nn.MSELoss()")

    # 4. Training Loop with Early Stopping
    EPOCHS = 120
    PATIENCE = 25

    print(f"\n--- 4. EXECUTING TRAINING LOOP (MAX {EPOCHS} EPOCHS, PATIENCE {PATIENCE}) ---")
    history = {"epoch": [], "train_loss": [], "val_loss": []}

    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None
    best_epoch = 1

    for epoch in range(1, EPOCHS + 1):
        # Training Phase
        model.train()
        running_tr_loss = 0.0
        total_tr_samples = 0

        for bx, by in train_loader:
            bx = bx.to(device)

            optimizer.zero_grad()
            x_hat = model(bx)
            loss = criterion(x_hat, bx)
            loss.backward()
            optimizer.step()

            running_tr_loss += loss.item() * bx.size(0)
            total_tr_samples += bx.size(0)

        ep_tr_loss = running_tr_loss / total_tr_samples

        # Validation Phase
        model.eval()
        running_val_loss = 0.0
        total_val_samples = 0

        with torch.no_grad():
            for vx, vy in val_loader:
                vx = vx.to(device)
                vx_hat = model(vx)
                v_loss = criterion(vx_hat, vx)

                running_val_loss += v_loss.item() * vx.size(0)
                total_val_samples += vx.size(0)

        ep_val_loss = running_val_loss / total_val_samples

        history["epoch"].append(epoch)
        history["train_loss"].append(ep_tr_loss)
        history["val_loss"].append(ep_val_loss)

        improved = ep_val_loss < best_val_loss
        if epoch % 10 == 0 or improved or epoch == 1:
            tag = " [BEST CHECKPOINT]" if improved else ""
            print(f"Epoch {epoch:03d}/{EPOCHS} | Train Reconstruction MSE: {ep_tr_loss:.6f} | Val MSE: {ep_val_loss:.6f}{tag}")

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

    # 5. Restore best weights & Compute Normal Latent Centroid
    print("\n--- 5. COMPUTING NORMAL LATENT CENTROID ---")
    model.load_state_dict(best_model_state)
    model.eval()

    with torch.no_grad():
        train_z = model.encode(X_norm_train.to(device))
        normal_latent_centroid = torch.mean(train_z, dim=0).cpu()

    print(f"Normal Latent Centroid (mu_z) computed across {len(X_norm_train)} training samples.")
    print(f"Centroid Coordinates: {[round(float(c), 4) for c in normal_latent_centroid]}")

    # 6. Save Best Checkpoint Payload
    print("\n--- 6. SAVING CHECKPOINT & ARTIFACTS ---")
    payload = {
        "state_dict": best_model_state,
        "input_dim": input_dim,
        "hidden_dim": HIDDEN_DIM,
        "latent_dim": LATENT_DIM,
        "normal_latent_centroid": normal_latent_centroid.tolist(),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "oof_baseline": oof_stats
    }
    torch.save(payload, CHECKPOINT_PATH)
    print(f"✓ Saved Model Checkpoint + Latent Centroid to: {CHECKPOINT_PATH}")

    # Save metrics history
    history_payload = {
        "training_history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "oof_baseline": oof_stats
    }
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)

    # 7. Plot Learning Curves
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(history["epoch"], history["train_loss"], label="Train Reconstruction MSE", color="#1f77b4", lw=2)
    ax.plot(history["epoch"], history["val_loss"], label="Val Reconstruction MSE", color="#ff7f0e", lw=2, linestyle="--")
    ax.axvline(best_epoch, color="#2ca02c", linestyle=":", label=f"Best Checkpoint (Epoch {best_epoch})")
    ax.set_title("Autoencoder Reconstruction Learning Curves (Normal Logs Only)", fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    plt.tight_layout()
    plt.savefig(CURVES_PLOT_PATH, dpi=160)
    plt.close(fig)
    print(f"✓ Saved Reconstruction Curves to: {CURVES_PLOT_PATH}")

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE: Autoencoder model ready for threshold calibration.")
    print("=" * 80)


if __name__ == "__main__":
    train_autoencoder()


if __name__ == "__main__":
    train_autoencoder()
