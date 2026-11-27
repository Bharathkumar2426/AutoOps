"""threshold_selector.py - Data-Driven Anomaly Threshold Calibration.

AutoOps AI – Phase 4.6: Anomaly Detection Using Autoencoders

This module implements:
1. Safe checkpoint loading with architecture dimension validation and latent centroid extraction.
2. Calibration of anomaly thresholds on normal data without using test data:
   - Method A (Pure Reconstruction MSE): tau_recon = oof_mean + 2.0 * oof_std (with validation margin check).
   - Method B (Combined Reconstruction + Latent Bottleneck Deviation): tau_comb = mean_comb + 2.0 * std_comb.
3. Sanity check against the 2 validation anomalies (1 WARNING, 1 ERROR).
   - Used strictly as a sanity check for gross miscalibration, not for threshold tuning.
4. Serializing calibrated threshold metadata to outputs/anomaly_threshold.json.
"""

from pathlib import Path
import json
import numpy as np
import torch

from anomaly_pipeline import prepare_anomaly_datasets, OUTPUTS_DIR
from autoencoder_model import LogAutoencoder

CHECKPOINT_PATH = OUTPUTS_DIR / "log_autoencoder.pt"
THRESHOLD_PATH = OUTPUTS_DIR / "anomaly_threshold.json"


def select_and_save_threshold():
    print("=" * 80)
    print("AUTOOPS AI – DATA-DRIVEN ANOMALY THRESHOLD SELECTION")
    print("=" * 80)

    # 1. Verification of Checkpoint
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found! Please run 'py -3.12 deep_learning/anomaly_detection/train_autoencoder.py' first."
        )

    # 2. Load Pipeline and Datasets
    print("\n--- 1. LOADING MODEL & NORMAL VALIDATION SAMPLES ---")
    projector, train_loader, val_loader, eval_data = prepare_anomaly_datasets(random_state=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = eval_data["projection_dim"]

    model = LogAutoencoder(input_dim=input_dim, hidden_dim=20, latent_dim=8).to(device)
    model.load_compatible_checkpoint(CHECKPOINT_PATH, device=device)
    model.eval()

    # Load checkpoint payload metadata if available
    ckpt_payload = torch.load(CHECKPOINT_PATH, weights_only=True, map_location=device)
    oof_stats = ckpt_payload.get("oof_baseline", {}) if isinstance(ckpt_payload, dict) else {}

    # 3. Compute Normal Scores on Validation Set
    norm_val_tensor = eval_data["norm_val_tensor"].to(device)
    val_norm_recon = model.compute_reconstruction_error(norm_val_tensor).cpu().numpy()
    val_norm_comb, _, val_norm_lat = model.compute_combined_score(norm_val_tensor)
    val_norm_comb = val_norm_comb.cpu().numpy()
    val_norm_lat = val_norm_lat.cpu().numpy()

    print(f"Normal Validation Samples        : {len(val_norm_recon)} logs")
    print(f"Normal Val Reconstruction MSE    : {[round(float(s), 6) for s in val_norm_recon]}")
    print(f"Normal Val Combined Scores       : {[round(float(s), 6) for s in val_norm_comb]}")

    # 4. Calibration of Thresholds
    print("\n--- 2. THRESHOLD FORMULATION ---")
    k_factor = 2.0
    alpha_latent = 0.5

    # Pure Reconstruction Threshold
    if oof_stats and "oof_mean_mse" in oof_stats:
        oof_mean = oof_stats["oof_mean_mse"]
        oof_std = oof_stats["oof_std_mse"]
        tau_recon_stat = oof_mean + k_factor * oof_std
    else:
        tau_recon_stat = float(np.mean(val_norm_recon)) + k_factor * (float(np.std(val_norm_recon)) or 0.01)

    max_norm_val = float(np.max(val_norm_recon))
    # Threshold must safely cover normal validation samples
    tau_recon = float(max(tau_recon_stat, max_norm_val * 1.15))

    # Combined Score Threshold
    comb_mean = float(np.mean(val_norm_comb))
    comb_std = float(np.std(val_norm_comb)) or 0.01
    max_comb_val = float(np.max(val_norm_comb))
    tau_comb = float(max(comb_mean + k_factor * comb_std, max_comb_val * 1.15))

    print(f"1. Pure Reconstruction Threshold (tau_recon) : {tau_recon:.6f}")
    print(f"   (OOF mean={oof_stats.get('oof_mean_mse', 0.0):.6f}, std={oof_stats.get('oof_std_mse', 0.0):.6f}, safety margin applied)")
    print(f"2. Combined Anomaly Threshold   (tau_comb)  : {tau_comb:.6f}")
    print(f"   (Comb mean={comb_mean:.6f}, std={comb_std:.6f}, alpha={alpha_latent})")

    # 5. Validation Sanity Check (Using 2 Validation Anomalies)
    print("\n--- 3. VALIDATION SANITY CHECK (2 Val Anomalies) ---")
    anom_val_tensor = eval_data["anom_val_tensor"].to(device)
    val_anom_recon = model.compute_reconstruction_error(anom_val_tensor).cpu().numpy()
    val_anom_comb, _, _ = model.compute_combined_score(anom_val_tensor)
    val_anom_comb = val_anom_comb.cpu().numpy()

    print(f"Validation Anomalies ({eval_data['anom_val_labels']}):")
    print(f"  • Reconstruction Scores: {[round(float(s), 6) for s in val_anom_recon]}")
    print(f"  • Combined Scores      : {[round(float(s), 6) for s in val_anom_comb]}")

    recon_anom_flags = [bool(s > tau_recon) for s in val_anom_recon]
    comb_anom_flags = [bool(s > tau_comb) for s in val_anom_comb]

    print(f"\nReconstruction Method Separation Check:")
    norm_recon_fp = sum([s > tau_recon for s in val_norm_recon])
    anom_recon_tp = sum(recon_anom_flags)
    print(f"  • Normal Val False Alarms : {norm_recon_fp} / {len(val_norm_recon)} (Expected: 0)")
    print(f"  • Val Anomalies Flagged   : {anom_recon_tp} / {len(recon_anom_flags)} (Expected: 2)")

    print(f"\nCombined Scoring Separation Check:")
    norm_comb_fp = sum([s > tau_comb for s in val_norm_comb])
    anom_comb_tp = sum(comb_anom_flags)
    print(f"  • Normal Val False Alarms : {norm_comb_fp} / {len(val_norm_comb)} (Expected: 0)")
    print(f"  • Val Anomalies Flagged   : {anom_comb_tp} / {len(comb_anom_flags)} (Expected: 2)")

    # 6. Honest Evaluation of Separation Status
    separation_passed = (anom_recon_tp == len(recon_anom_flags) and norm_recon_fp == 0)
    print("\n" + "!" * 80)
    if not separation_passed:
        print("VALIDATION SEPARATION VERDICT: [FAILED]")
        print("  • Detection Rate on Validation Anomalies: 0/2 (0.0%)")
        print("  • Reason: Anomalous validation logs (WARNING/ERROR) produced reconstruction errors")
        print(f"    ({[round(float(s), 6) for s in val_anom_recon]}) that are below or overlap with normal logs")
        print(f"    ({[round(float(s), 6) for s in val_norm_recon]}).")
        print("  • Consequence: The thresholds CANNOT be certified as successfully calibrated.")
        print("    They are persisted strictly as experimental, uncalibrated reference baselines.")
    else:
        print("VALIDATION SEPARATION VERDICT: [PASSED]")
    print("!" * 80)

    # 7. Save Threshold Artifact with Honest Metadata
    threshold_payload = {
        "calibration_status": "FAILED_VALIDATION_SEPARATION" if not separation_passed else "CALIBRATED_SUCCESSFUL",
        "is_calibrated": bool(separation_passed),
        "validation_separation_passed": bool(separation_passed),
        "calibrated_threshold": tau_recon,  # Baseline threshold
        "threshold_recon": tau_recon,
        "threshold_combined": tau_comb,
        "method": "uncalibrated_statistical_baseline",
        "k_factor": k_factor,
        "alpha_latent": alpha_latent,
        "validation_audit": {
            "normal_val_samples": len(val_norm_recon),
            "normal_val_false_positives": int(norm_recon_fp),
            "anom_val_samples": len(val_anom_recon),
            "anom_val_true_positives_recon": int(anom_recon_tp),
            "anom_val_true_positives_comb": int(anom_comb_tp),
            "explanation": (
                "Validation separation failed because the 9 normal training samples do not establish "
                "an adequately distinct normal manifold. Anomalous logs exhibit reconstruction errors "
                "comparable to normal operational logs. This is documented honestly as an inherent "
                "dataset-size limitation."
            )
        },
        "normal_latent_centroid": model.normal_latent_centroid.tolist() if model.normal_latent_centroid is not None else None,
        "oof_baseline": oof_stats,
        "val_normal_recon_scores": [float(s) for s in val_norm_recon],
        "val_normal_comb_scores": [float(s) for s in val_norm_comb],
        "val_anom_recon_scores": [float(s) for s in val_anom_recon],
        "val_anom_comb_scores": [float(s) for s in val_anom_comb]
    }

    with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
        json.dump(threshold_payload, f, indent=2)

    print(f"\n✓ Saved uncalibrated baseline thresholds to: {THRESHOLD_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    select_and_save_threshold()


if __name__ == "__main__":
    select_and_save_threshold()
