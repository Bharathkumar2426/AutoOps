"""anomaly_inferencer.py - Standardized Inference Engine for Autoencoder Anomaly Detection.

AutoOps AI – Phase 4.8: Model Saving and Integration Preparation

This module implements AutoencoderAnomalyInferencer:
1. Standardizes unsupervised log anomaly detection into an AnomalyDetectionResult schema.
2. Preserves the exact continuous deterministic random projection (D=32) from Phase 4.6.
3. Computes Mean Squared Error (MSE) reconstruction loss and optional latent deviation.
4. Compares against the calibrated reference threshold tau without retuning or modifying weights.
5. Handles empty, whitespace, and out-of-vocabulary inputs gracefully with structured errors.
6. Enforces safe PyTorch loading with weights_only=True and tensor shape verification.
"""

from pathlib import Path
import time
import json
from typing import Dict, Any, Optional
import numpy as np
import torch

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "deep_learning" / "sequence_learning"))
sys.path.insert(0, str(PROJECT_ROOT / "deep_learning" / "anomaly_detection"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from schemas import AnomalyDetectionResult
from base_inferencer import BaseAnomalyDetector
from vocabulary import Vocabulary
from anomaly_pipeline import DeterministicProjector
from autoencoder_model import LogAutoencoder


class AutoencoderAnomalyInferencer(BaseAnomalyDetector):
    """
    Standardized inference engine for the Phase 4.6 Autoencoder Anomaly Detector.
    """
    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        threshold_path: Optional[Path] = None,
        vocab_path: Optional[Path] = None,
        artifact_root: Optional[Path] = None
    ):
        super().__init__(artifact_root=artifact_root)
        root = self.artifact_root or PROJECT_ROOT
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else (
            root / "deep_learning" / "anomaly_detection" / "outputs" / "log_autoencoder.pt"
        )
        self.threshold_path = Path(threshold_path) if threshold_path else (
            root / "deep_learning" / "anomaly_detection" / "outputs" / "anomaly_threshold.json"
        )
        self.vocab_path = Path(vocab_path) if vocab_path else (
            root / "deep_learning" / "sequence_learning" / "outputs" / "log_vocab.json"
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.projector = None
        self.model = None
        self.tau_recon = 0.050527
        self.tau_comb = 0.050527
        self.alpha_latent = 0.5
        self.threshold_calibrated = False

    def validate(self) -> bool:
        return self.checkpoint_path.exists() and self.threshold_path.exists() and self.vocab_path.exists()

    def load(self) -> None:
        if not self.validate():
            raise FileNotFoundError(
                f"Autoencoder artifacts missing!\n"
                f"Checkpoint: {self.checkpoint_path} (exists={self.checkpoint_path.exists()})\n"
                f"Threshold: {self.threshold_path} (exists={self.threshold_path.exists()})\n"
                f"Vocab: {self.vocab_path} (exists={self.vocab_path.exists()})"
            )

        # 1. Load vocabulary and projector
        vocab = Vocabulary.load(self.vocab_path)
        self.projector = DeterministicProjector(vocab=vocab, projection_dim=32, seed=42)

        # 2. Load threshold metadata
        with open(self.threshold_path, "r", encoding="utf-8") as f:
            t_data = json.load(f)
        self.tau_recon = float(t_data.get("threshold_recon", t_data.get("calibrated_threshold", 0.050527)))
        self.tau_comb = float(t_data.get("threshold_combined", self.tau_recon))
        self.alpha_latent = float(t_data.get("alpha_latent", 0.5))
        self.threshold_calibrated = bool(t_data.get("is_calibrated", False))

        # 3. Reconstruct model and load checkpoint
        self.model = LogAutoencoder(input_dim=32, hidden_dim=20, latent_dim=8).to(self.device)
        self.model.load_compatible_checkpoint(self.checkpoint_path, device=self.device)
        self.model.eval()
        self.is_loaded = True

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "model_name": "LogAutoencoder",
            "framework": "pytorch",
            "task_type": "unsupervised_anomaly_detection",
            "input_dim": 32,
            "hidden_dim": 20,
            "latent_dim": 8,
            "threshold_recon": self.tau_recon,
            "is_threshold_calibrated": self.threshold_calibrated,
            "checkpoint_path": str(self.checkpoint_path)
        }

    def detect(self, message: str) -> AnomalyDetectionResult:
        if not self.is_loaded:
            self.load()

        t0 = time.perf_counter()

        if not message or not isinstance(message, str) or not message.strip():
            return AnomalyDetectionResult(
                model_name="LogAutoencoder",
                input_message=message,
                status="REJECTED",
                error="Empty or whitespace-only log message provided. Cannot score."
            )

        cleaned = message.strip()
        tensor_x = self.projector.transform_text_to_tensor(cleaned).to(self.device)

        with torch.no_grad():
            recon_mse = float(self.model.compute_reconstruction_error(tensor_x).item())
            comb_score, _, lat_dev = self.model.compute_combined_score(tensor_x, alpha=self.alpha_latent)
            comb_score = float(comb_score.item())
            lat_dev = float(lat_dev.item())

        is_anomaly = bool(recon_mse > self.tau_recon)
        severity = "ANOMALY DETECTED" if is_anomaly else "NORMAL TELEMETRY"
        delta = recon_mse - self.tau_recon
        latency = (time.perf_counter() - t0) * 1000.0

        tokens = self.projector.tokenizer.tokenize(cleaned)
        unknown_tokens = [t for t in tokens if self.projector.vocab.get_idx(t) == 1]

        return AnomalyDetectionResult(
            model_name="LogAutoencoder",
            input_message=cleaned,
            is_anomaly=is_anomaly,
            severity_status=severity,
            reconstruction_mse=round(recon_mse, 6),
            threshold=round(self.tau_recon, 6),
            threshold_delta=round(delta, 6),
            combined_score=round(comb_score, 6),
            latent_deviation=round(lat_dev, 6),
            is_threshold_calibrated=self.threshold_calibrated,
            inference_latency_ms=latency,
            status="SUCCESS",
            metadata={
                "token_count": len(tokens),
                "unknown_tokens": unknown_tokens,
                "all_tokens_unknown": bool(len(tokens) > 0 and len(unknown_tokens) == len(tokens))
            }
        )
