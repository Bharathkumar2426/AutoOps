"""model_integration - Central Model Persistence, Loading, and Integration Package for AutoOps AI.

AutoOps AI – Phase 4.8: Model Saving and Integration Preparation
"""

from .schemas import (
    ClassificationResult,
    AnomalyDetectionResult,
    ModelManifest,
    HealthCheckReport,
    ModelHealthStatus
)
from .base_inferencer import (
    BaseInferencer,
    BaseLogClassifier,
    BaseAnomalyDetector
)
from .classifiers import (
    NaiveBayesLogInferencer,
    MLPLogInferencer,
    LSTMLogInferencer
)
from .anomaly_inferencer import AutoencoderAnomalyInferencer
from .artifact_manager import ArtifactManager
from .model_registry import ModelRegistry

__all__ = [
    "ClassificationResult",
    "AnomalyDetectionResult",
    "ModelManifest",
    "HealthCheckReport",
    "ModelHealthStatus",
    "BaseInferencer",
    "BaseLogClassifier",
    "BaseAnomalyDetector",
    "NaiveBayesLogInferencer",
    "MLPLogInferencer",
    "LSTMLogInferencer",
    "AutoencoderAnomalyInferencer",
    "ArtifactManager",
    "ModelRegistry"
]
