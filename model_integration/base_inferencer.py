"""base_inferencer.py - Abstract Base Inferencer Classes.

AutoOps AI – Phase 4.8: Model Saving and Integration Preparation

This module defines abstract base classes establishing consistent public contracts:
1. BaseInferencer: Root abstract class with lifecycle methods: load(), validate(), and get_metadata().
2. BaseLogClassifier: Abstract base class for 3-class log classification models returning ClassificationResult.
3. BaseAnomalyDetector: Abstract base class for unsupervised anomaly detection models returning AnomalyDetectionResult.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional
import time

from schemas import ClassificationResult, AnomalyDetectionResult, ModelManifest


class BaseInferencer(ABC):
    """
    Abstract base interface for all models integrated into AutoOps AI.
    Guarantees consistent lifecycle, health validation, and metadata access.
    """
    def __init__(self, artifact_root: Optional[Path] = None):
        self.artifact_root = Path(artifact_root) if artifact_root else None
        self.is_loaded = False
        self.manifest: Optional[ModelManifest] = None

    @abstractmethod
    def load(self) -> None:
        """Loads model weights, preprocessors, and configurations into memory."""
        pass

    @abstractmethod
    def validate(self) -> bool:
        """Validates that all required artifacts and dependencies exist and are non-empty."""
        pass

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        """Returns structured metadata about the model architecture and configuration."""
        pass


class BaseLogClassifier(BaseInferencer):
    """
    Abstract base class for all log classification models (Naive Bayes, MLP, LSTM).
    Standardizes inference to return ClassificationResult.
    """
    @abstractmethod
    def predict(self, message: str) -> ClassificationResult:
        """
        Classifies a single log message string.
        Must handle empty, whitespace, and out-of-vocabulary inputs gracefully.
        """
        pass


class BaseAnomalyDetector(BaseInferencer):
    """
    Abstract base class for unsupervised anomaly detection models (Autoencoder).
    Standardizes inference to return AnomalyDetectionResult.
    """
    @abstractmethod
    def detect(self, message: str) -> AnomalyDetectionResult:
        """
        Scores a single log message for anomalies using reconstruction error.
        Must handle empty, whitespace, and out-of-vocabulary inputs gracefully.
        """
        pass
