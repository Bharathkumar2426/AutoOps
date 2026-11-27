"""detect_anomalies.py - Standalone Anomaly Detection CLI for Custom Software Logs.

AutoOps AI – Phase 4.6: Anomaly Detection Using Autoencoders

This module provides:
1. Loading the trained LogAutoencoder checkpoint with safe architecture verification.
2. Loading calibrated threshold metadata (outputs/anomaly_threshold.json).
3. Processing custom log message strings via CLI argument or interactive prompt.
4. Robust input validation:
   - Gracefully rejecting empty, None, or whitespace-only inputs.
5. Converting input into continuous 32-dimensional representation via DeterministicProjector.
6. Computing both Pure Reconstruction MSE and Combined Anomaly Score:
   - Recon MSE = mean((x - x_hat)^2)
   - Combined  = Recon MSE + 0.5 * mean((z - mu_z)^2)
7. Binary Decision:
   - Anomaly Detected if Recon Score > tau_recon (or Combined > tau_comb).
   - Normal Telemetry if Recon Score <= tau_recon.
8. Diagnostics:
   - Reporting distance from threshold and token diagnostics.
"""

import sys
from pathlib import Path
import json
from typing import Dict, Any
import torch

from anomaly_pipeline import DeterministicProjector, OUTPUTS_DIR
from autoencoder_model import LogAutoencoder

# Import Sequence Learning components from Phase 4.5
SEQ_DIR = Path(__file__).resolve().parent.parent / "sequence_learning"
sys.path.insert(0, str(SEQ_DIR))
from vocabulary import Vocabulary

CHECKPOINT_PATH = OUTPUTS_DIR / "log_autoencoder.pt"
THRESHOLD_PATH = OUTPUTS_DIR / "anomaly_threshold.json"
VOCAB_PATH = SEQ_DIR / "outputs" / "log_vocab.json"


class LogAnomalyDetector:
    """
    Inference engine for continuous Autoencoder-based log anomaly detection.
    """
    def __init__(
        self,
        checkpoint_path: Path = CHECKPOINT_PATH,
        threshold_path: Path = THRESHOLD_PATH,
        vocab_path: Path = VOCAB_PATH
    ):
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found at: {checkpoint_path}")
        if not threshold_path.exists():
            raise FileNotFoundError(f"Threshold metadata not found at: {threshold_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if vocab_path.exists():
            vocab = Vocabulary.load(vocab_path)
        else:
            vocab = Vocabulary()

        self.projector = DeterministicProjector(vocab=vocab, projection_dim=32)

        with open(threshold_path, "r", encoding="utf-8") as f:
            t_data = json.load(f)
        self.tau_recon = float(t_data.get("threshold_recon", t_data.get("calibrated_threshold")))
        self.tau_comb = float(t_data.get("threshold_combined", self.tau_recon))
        self.alpha_latent = float(t_data.get("alpha_latent", 0.5))

        self.model = LogAutoencoder(input_dim=32, hidden_dim=20, latent_dim=8).to(self.device)
        self.model.load_compatible_checkpoint(checkpoint_path, device=self.device)
        self.model.eval()

    def detect(self, message: str) -> Dict[str, Any]:
        """
        Evaluates a single log message string for anomalies.
        """
        if not message or not isinstance(message, str) or not message.strip():
            return {
                "message": message,
                "error": "Empty or whitespace-only log message provided. Cannot score.",
                "is_anomaly": None,
                "recon_mse": 0.0,
                "combined_score": 0.0,
                "threshold": self.tau_recon,
                "status": "REJECTED"
            }

        cleaned = message.strip()
        tensor_x = self.projector.transform_text_to_tensor(cleaned).to(self.device)

        with torch.no_grad():
            recon_mse = float(self.model.compute_reconstruction_error(tensor_x).item())
            comb_score, _, lat_dev = self.model.compute_combined_score(tensor_x, alpha=self.alpha_latent)
            comb_score = float(comb_score.item())
            lat_dev = float(lat_dev.item())

        is_anomaly = bool(recon_mse > self.tau_recon)
        status_str = "ANOMALY DETECTED" if is_anomaly else "NORMAL TELEMETRY"
        delta = recon_mse - self.tau_recon

        tokens = self.projector.tokenizer.tokenize(cleaned)
        known_tokens = [t for t in tokens if self.projector.vocab.get_idx(t) != 1]
        unknown_tokens = [t for t in tokens if self.projector.vocab.get_idx(t) == 1]

        return {
            "message": cleaned,
            "error": None,
            "is_anomaly": is_anomaly,
            "status": status_str,
            "recon_mse": recon_mse,
            "threshold_recon": self.tau_recon,
            "combined_score": comb_score,
            "threshold_comb": self.tau_comb,
            "latent_deviation": lat_dev,
            "threshold_delta": delta,
            "token_count": len(tokens),
            "known_token_count": len(known_tokens),
            "unknown_token_count": len(unknown_tokens),
            "unknown_tokens": unknown_tokens,
            "all_tokens_unknown": bool(len(tokens) > 0 and len(known_tokens) == 0)
        }


def display_detection(res: Dict[str, Any]):
    print("=" * 75)
    print("AUTOOPS AI – AUTOENCODER LOG ANOMALY DETECTION INFERENCE")
    print("=" * 75)

    if res["error"]:
        print("Status : REJECTED")
        print(f"Reason : {res['error']}")
        print("=" * 75)
        return

    print(f"Input Log Message        : \"{res['message']}\"")
    print(f"Token Analysis           : {res['token_count']} total ({res['known_token_count']} known, {res['unknown_token_count']} unknown)")
    if res["unknown_token_count"] > 0:
        print(f"  • Unknown Words (<UNK>): {res['unknown_tokens']}")
        if res["all_tokens_unknown"]:
            print("  • Note: All words are out-of-vocabulary; projected via unit <UNK> representation vector.")
    print(f"Reconstruction MSE       : {res['recon_mse']:.6f} (Threshold tau: {res['threshold_recon']:.6f})")
    print(f"Combined Anomaly Score   : {res['combined_score']:.6f} (Threshold tau: {res['threshold_comb']:.6f})")
    print(f"Latent Centroid Dev      : {res['latent_deviation']:.6f}")

    if res["is_anomaly"]:
        print(f"\nDECISION                 : >>> [ANOMALY DETECTED] <<<")
        print(f"Reconstruction Margin    : +{res['threshold_delta']:.6f} above threshold")
    else:
        print(f"\nDECISION                 : [NORMAL TELEMETRY]")
        print(f"Safety Margin            : {abs(res['threshold_delta']):.6f} below threshold")

    print("\n[ADVISORY NOTICE]:")
    print("Thresholds are statistical reference baselines derived from an educational dataset")
    print("(9 normal training logs). Validation separation was 0/2; decisions are advisory.")
    print("=" * 75)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_msg = " ".join(sys.argv[1:])
    else:
        test_msg = "Database connection failed: connection pool exhausted"

    detector = LogAnomalyDetector()
    result = detector.detect(test_msg)
    display_detection(result)
