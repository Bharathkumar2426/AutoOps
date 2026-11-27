"""model_registry.py - Central Model Registry and Unified Loading Factory.

AutoOps AI – Phase 4.8: Model Saving and Integration Preparation

This module provides ModelRegistry:
1. Centralized factory for instantiating and caching loaded models.
2. Unified interface for:
   - get_classifier(name: str) -> Naive Bayes, MLP, or LSTM inferencers.
   - get_anomaly_detector() -> Autoencoder inferencer.
3. System-wide health checks: verify_all_models().
4. Non-destructive artifact export to an isolated directory.
5. Configurable artifact root for independent integration testing.
"""

from pathlib import Path
from typing import Dict, Any, Optional, List
import time

from schemas import HealthCheckReport
from artifact_manager import ArtifactManager, PROJECT_ROOT
from base_inferencer import BaseLogClassifier, BaseAnomalyDetector
from classifiers import NaiveBayesLogInferencer, MLPLogInferencer, LSTMLogInferencer
from anomaly_inferencer import AutoencoderAnomalyInferencer


class ModelRegistry:
    """
    Central access point and lifecycle manager for all AutoOps AI models.
    """
    def __init__(self, artifact_root: Optional[Path] = None):
        self.artifact_root = Path(artifact_root) if artifact_root else PROJECT_ROOT
        self.artifact_manager = ArtifactManager(project_root=self.artifact_root)
        self._classifier_cache: Dict[str, BaseLogClassifier] = {}
        self._anomaly_cache: Optional[BaseAnomalyDetector] = None

    def list_available_models(self) -> Dict[str, str]:
        """Lists all registered models and their task types."""
        return {
            "naive_bayes": "Multiclass Log Classification (Phase 3)",
            "mlp": "Deep Learning Log Classification (Phase 4.4)",
            "lstm": "Sequence Learning Log Classification (Phase 4.5)",
            "autoencoder": "Unsupervised Anomaly Detection (Phase 4.6)"
        }

    def health_check(self) -> HealthCheckReport:
        """Inspects all 4 models and returns a system-wide readiness report."""
        return self.artifact_manager.verify_artifacts()

    def get_classifier(self, model_name: str) -> BaseLogClassifier:
        """
        Factory method retrieving a loaded, validated log classification inferencer.
        Supported names: 'naive_bayes', 'mlp', 'lstm'.
        """
        key = model_name.strip().lower()

        if key in self._classifier_cache:
            return self._classifier_cache[key]

        if key in ["naive_bayes", "nb"]:
            inferencer = NaiveBayesLogInferencer(artifact_root=self.artifact_root)
        elif key in ["mlp", "pytorch_mlp"]:
            inferencer = MLPLogInferencer(artifact_root=self.artifact_root)
        elif key in ["lstm", "pytorch_lstm"]:
            inferencer = LSTMLogInferencer(artifact_root=self.artifact_root)
        else:
            raise ValueError(
                f"Unknown classifier model name: '{model_name}'. "
                f"Supported classifiers: {list(self.list_available_models().keys())[:3]}"
            )

        inferencer.load()
        self._classifier_cache[key] = inferencer
        return inferencer

    def get_anomaly_detector(self) -> BaseAnomalyDetector:
        """
        Factory method retrieving the loaded, validated Autoencoder anomaly inferencer.
        """
        if self._anomaly_cache is not None:
            return self._anomaly_cache

        inferencer = AutoencoderAnomalyInferencer(artifact_root=self.artifact_root)
        inferencer.load()
        self._anomaly_cache = inferencer
        return inferencer

    def export_all_artifacts(self, export_dir: Optional[Path] = None) -> Dict[str, Dict[str, Path]]:
        """
        Non-destructively copies all model artifacts and manifests to export_dir.
        """
        if export_dir:
            self.artifact_manager.export_root = Path(export_dir)
        return self.artifact_manager.export_artifacts()
