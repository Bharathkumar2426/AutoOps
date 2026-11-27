"""schemas.py - Strongly-Typed Schemas for AutoOps AI Model Integration.

AutoOps AI – Phase 4.8: Model Saving and Integration Preparation

This module defines unified dataclass schemas for:
1. ClassificationResult: Standardized output for log classification models (Naive Bayes, MLP, LSTM).
   - Strictly distinguishes uncalibrated model scores (e.g. raw softmax outputs) from calibrated confidence.
2. AnomalyDetectionResult: Standardized output for unsupervised anomaly detectors (Autoencoder).
   - Reports reconstruction error MSE, reference threshold, threshold delta, and anomaly status.
3. ModelManifest: Metadata schema documenting model version, architecture, feature shapes, and artifact locations.
4. HealthCheckReport: Health report evaluating availability and integrity of all integrated models.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional
import time


@dataclass
class ClassificationResult:
    """
    Standardized inference response schema for all log classification models.
    """
    model_name: str
    task_type: str = "multiclass_classification"
    input_message: str = ""
    predicted_label: Optional[str] = None
    confidence_score: float = 0.0
    is_calibrated: bool = False
    class_probabilities: Dict[str, float] = field(default_factory=dict)
    inference_latency_ms: float = 0.0
    status: str = "SUCCESS"
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts result dataclass to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class AnomalyDetectionResult:
    """
    Standardized inference response schema for unsupervised anomaly detection models.
    Keeps anomaly detection strictly separate from multiclass classification.
    """
    model_name: str
    task_type: str = "unsupervised_anomaly_detection"
    input_message: str = ""
    is_anomaly: Optional[bool] = None
    severity_status: str = "UNKNOWN"
    reconstruction_mse: float = 0.0
    threshold: float = 0.0
    threshold_delta: float = 0.0
    combined_score: Optional[float] = None
    latent_deviation: Optional[float] = None
    is_threshold_calibrated: bool = False
    inference_latency_ms: float = 0.0
    status: str = "SUCCESS"
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts result dataclass to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class ModelManifest:
    """
    Self-describing model metadata schema for serialized model packages.
    """
    model_name: str
    model_version: str
    task_type: str
    framework: str
    architecture: str
    input_dim: int
    num_classes: Optional[int] = None
    classes: List[str] = field(default_factory=list)
    preprocessing_type: str = "unknown"
    created_date: str = ""
    training_context: str = ""
    artifact_files: Dict[str, str] = field(default_factory=dict)
    hyperparameters: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts manifest dataclass to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class ModelHealthStatus:
    """Health and readiness status for an individual model."""
    model_name: str
    is_ready: bool
    status: str
    missing_artifacts: List[str] = field(default_factory=list)
    file_sizes_bytes: Dict[str, int] = field(default_factory=dict)
    notes: str = ""


@dataclass
class HealthCheckReport:
    """System-wide health check report across all integrated models."""
    timestamp: float = field(default_factory=time.time)
    all_ready: bool = False
    models: Dict[str, ModelHealthStatus] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
