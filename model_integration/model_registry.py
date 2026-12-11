"""model_registry.py - Central Model Registry and Lifecycle Manager.

AutoOps AI – Phase 4.8 & Phase 12.3: Model Saving and Lifecycle Management

Provides:
1. Centralized registration & metadata discovery from existing manifests and artifacts.
2. Thread-safe lazy/controlled loading, unloading, and safe reload/version validation.
3. Candidate validation that preserves active loaded models on failure.
4. Association of real evaluation run metadata without fabricating scores.
5. Full backward compatibility with Phase 4.8 and Phase 12.2 ModelRegistry APIs.
"""

from dataclasses import asdict, dataclass, field
import enum
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

from schemas import HealthCheckReport
from artifact_manager import ArtifactManager, PROJECT_ROOT
from base_inferencer import BaseLogClassifier, BaseAnomalyDetector
from classifiers import NaiveBayesLogInferencer, MLPLogInferencer, LSTMLogInferencer
from anomaly_inferencer import AutoencoderAnomalyInferencer


class ModelLifecycleStatus(str, enum.Enum):
    """Runtime and artifact lifecycle state of a registered model."""
    REGISTERED = "REGISTERED"
    READY = "READY"
    LOADED = "LOADED"
    UNAVAILABLE = "UNAVAILABLE"
    FAILED = "FAILED"


@dataclass
class ModelEvaluationMetadata:
    """Real evaluation metadata associated with a registered model."""
    evaluation_run_id: str
    model_id: str
    model_version: str
    dataset_ref: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    is_calibrated: bool = False
    evaluated_at: float = field(default_factory=time.time)
    status: str = "completed"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelLifecycleRecord:
    """Consistent metadata & runtime lifecycle record for a registered model."""
    model_id: str
    model_name: str
    model_type: str
    framework: str
    architecture: str
    active_version: str
    available_versions: List[str] = field(default_factory=list)
    manifest_present: bool = False
    artifacts_ready: bool = False
    missing_artifact_roles: List[str] = field(default_factory=list)
    input_schema: Dict[str, Any] = field(default_factory=dict)
    output_schema: Dict[str, Any] = field(default_factory=dict)
    preprocessing_requirements: str = ""
    training_metadata: Dict[str, Any] = field(default_factory=dict)
    loaded: bool = False
    lifecycle_status: str = ModelLifecycleStatus.REGISTERED.value
    registered_at: float = field(default_factory=time.time)
    loaded_at: Optional[float] = None
    last_error: Optional[str] = None
    evaluation_metadata: Optional[ModelEvaluationMetadata] = None
    version_history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self, sanitize_paths: bool = True) -> Dict[str, Any]:
        data = asdict(self)
        if self.evaluation_metadata is not None:
            data["evaluation_metadata"] = self.evaluation_metadata.to_dict()
        return data


class ModelVersionError(ValueError):
    """Raised when a requested model version does not exist or fails compatibility checks."""


class ModelRegistry:
    """
    Central access point and thread-safe lifecycle manager for all AutoOps AI models.
    """

    _MODEL_SPECS: Dict[str, Dict[str, Any]] = {
        "naive_bayes": {
            "display_name": "NaiveBayesLogClassifier",
            "task_type": "multiclass_classification",
            "framework": "scikit-learn",
            "manifest_file": "naive_bayes_manifest.json",
            "output_schema": "ClassificationResult",
        },
        "mlp": {
            "display_name": "LogClassifierMLP",
            "task_type": "multiclass_classification",
            "framework": "pytorch",
            "manifest_file": "mlp_manifest.json",
            "output_schema": "ClassificationResult",
        },
        "lstm": {
            "display_name": "LogClassifierLSTM",
            "task_type": "multiclass_classification",
            "framework": "pytorch",
            "manifest_file": "lstm_manifest.json",
            "output_schema": "ClassificationResult",
        },
        "autoencoder": {
            "display_name": "LogAutoencoder",
            "task_type": "unsupervised_anomaly_detection",
            "framework": "pytorch",
            "manifest_file": "autoencoder_manifest.json",
            "output_schema": "AnomalyDetectionResult",
        },
    }

    _ALIASES: Dict[str, str] = {
        "naive_bayes": "naive_bayes",
        "nb": "naive_bayes",
        "mlp": "mlp",
        "pytorch_mlp": "mlp",
        "lstm": "lstm",
        "pytorch_lstm": "lstm",
        "autoencoder": "autoencoder",
        "ae": "autoencoder",
    }

    def __init__(self, artifact_root: Optional[Path] = None):
        self.artifact_root = Path(artifact_root) if artifact_root else PROJECT_ROOT
        self.artifact_manager = ArtifactManager(project_root=self.artifact_root)
        self._classifier_cache: Dict[str, BaseLogClassifier] = {}
        self._anomaly_cache: Optional[BaseAnomalyDetector] = None
        self._lock = threading.RLock()
        self._records: Dict[str, ModelLifecycleRecord] = {}
        self.discover_and_register()

    @classmethod
    def normalize_model_id(cls, model_name: str) -> str:
        key = model_name.strip().lower()
        if key not in cls._ALIASES:
            raise ValueError(
                f"Unknown model identifier: '{model_name}'. "
                f"Supported models: {list(cls._MODEL_SPECS.keys())}"
            )
        return cls._ALIASES[key]

    def _read_manifest_data(self, manifest_file: str) -> Optional[Dict[str, Any]]:
        path = self.artifact_manager.manifest_dir / manifest_file
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def discover_and_register(self) -> Dict[str, ModelLifecycleRecord]:
        """
        Discovers all registered models, reads existing manifests (without inventing missing
        history/metrics), and verifies artifact presence on disk.
        """
        with self._lock:
            source_paths = self.artifact_manager.get_source_paths()
            now = time.time()
            for model_id, spec in self._MODEL_SPECS.items():
                manifest = self._read_manifest_data(spec["manifest_file"])
                files = source_paths.get(model_id, {})
                missing_roles = [role for role, p in files.items() if not p.exists()]
                artifacts_ready = len(missing_roles) == 0

                existing = self._records.get(model_id)
                is_loaded = (
                    (model_id == "autoencoder" and self._anomaly_cache is not None)
                    or (model_id != "autoencoder" and model_id in self._classifier_cache)
                )

                version = str(manifest.get("model_version")) if manifest and manifest.get("model_version") else "unknown"
                available_versions = [version] if version != "unknown" else []

                if is_loaded:
                    status = ModelLifecycleStatus.LOADED.value
                elif artifacts_ready:
                    status = ModelLifecycleStatus.READY.value
                else:
                    status = ModelLifecycleStatus.UNAVAILABLE.value

                training_meta: Dict[str, Any] = {}
                if manifest:
                    if manifest.get("created_date"):
                        training_meta["created_phase"] = manifest["created_date"]
                    if manifest.get("training_context"):
                        training_meta["training_context"] = manifest["training_context"]
                    if manifest.get("hyperparameters"):
                        training_meta["hyperparameters"] = manifest["hyperparameters"]

                record = ModelLifecycleRecord(
                    model_id=model_id,
                    model_name=str(manifest.get("model_name")) if manifest and manifest.get("model_name") else spec["display_name"],
                    model_type=str(manifest.get("task_type")) if manifest and manifest.get("task_type") else spec["task_type"],
                    framework=str(manifest.get("framework")) if manifest and manifest.get("framework") else spec["framework"],
                    architecture=str(manifest.get("architecture", "unknown")) if manifest else "unknown",
                    active_version=version,
                    available_versions=available_versions,
                    manifest_present=manifest is not None,
                    artifacts_ready=artifacts_ready,
                    missing_artifact_roles=missing_roles,
                    input_schema={
                        "input_dim": manifest.get("input_dim") if manifest else None,
                        "input_type": "raw_log_line",
                    },
                    output_schema={
                        "schema": spec["output_schema"],
                        "num_classes": manifest.get("num_classes") if manifest else None,
                        "classes": manifest.get("classes", []) if manifest else [],
                    },
                    preprocessing_requirements=str(manifest.get("preprocessing_type", "")) if manifest else "",
                    training_metadata=training_meta,
                    loaded=is_loaded,
                    lifecycle_status=status,
                    registered_at=existing.registered_at if existing else now,
                    loaded_at=existing.loaded_at if existing else None,
                    last_error=existing.last_error if existing else None,
                    evaluation_metadata=existing.evaluation_metadata if existing else None,
                    version_history=list(existing.version_history) if existing else [
                        {
                            "timestamp": now,
                            "actor": "system",
                            "action": "registered",
                            "version": version,
                            "status": status,
                            "details": "Initial manifest and artifact discovery",
                        }
                    ],
                )
                self._records[model_id] = record
            return dict(self._records)

    def list_available_models(self) -> Dict[str, str]:
        """Lists all registered models and their task types."""
        return {
            "naive_bayes": "Multiclass Log Classification (Phase 3)",
            "mlp": "Deep Learning Log Classification (Phase 4.4)",
            "lstm": "Sequence Learning Log Classification (Phase 4.5)",
            "autoencoder": "Unsupervised Anomaly Detection (Phase 4.6)",
        }

    def list_lifecycle_records(self) -> List[ModelLifecycleRecord]:
        """Returns lifecycle records for all registered models."""
        with self._lock:
            self.discover_and_register()
            return [self._records[k] for k in self._MODEL_SPECS]

    def get_lifecycle_record(self, model_id: str) -> ModelLifecycleRecord:
        """Returns the lifecycle record for a specific model."""
        norm_id = self.normalize_model_id(model_id)
        with self._lock:
            self.discover_and_register()
            return self._records[norm_id]

    def health_check(self) -> HealthCheckReport:
        """Inspects all 4 models and returns a system-wide readiness report."""
        return self.artifact_manager.verify_artifacts()

    def _instantiate_inferencer(self, norm_id: str):
        if norm_id == "naive_bayes":
            return NaiveBayesLogInferencer(artifact_root=self.artifact_root)
        if norm_id == "mlp":
            return MLPLogInferencer(artifact_root=self.artifact_root)
        if norm_id == "lstm":
            return LSTMLogInferencer(artifact_root=self.artifact_root)
        if norm_id == "autoencoder":
            return AutoencoderAnomalyInferencer(artifact_root=self.artifact_root)
        raise ValueError(f"Unsupported model id '{norm_id}'.")

    def get_classifier(self, model_name: str) -> BaseLogClassifier:
        """
        Thread-safe factory retrieving a loaded, validated log classification inferencer.
        Supported names: 'naive_bayes', 'mlp', 'lstm'.
        """
        norm_id = self.normalize_model_id(model_name)
        if norm_id == "autoencoder":
            raise ValueError(
                f"Unknown classifier model name: '{model_name}'. "
                f"Supported classifiers: {list(self.list_available_models().keys())[:3]}"
            )

        with self._lock:
            if norm_id in self._classifier_cache:
                return self._classifier_cache[norm_id]

            inferencer = self._instantiate_inferencer(norm_id)
            try:
                inferencer.load()
            except Exception as exc:
                rec = self._records.get(norm_id)
                if rec is not None:
                    rec.last_error = f"{type(exc).__name__}: {exc}"
                    rec.lifecycle_status = ModelLifecycleStatus.FAILED.value
                    rec.version_history.append({
                        "timestamp": time.time(),
                        "actor": "system",
                        "action": "load_failed",
                        "version": rec.active_version,
                        "status": "FAILED",
                        "details": type(exc).__name__,
                    })
                raise
            self._classifier_cache[norm_id] = inferencer
            rec = self._records.get(norm_id)
            if rec is not None:
                now = time.time()
                rec.loaded = True
                rec.loaded_at = now
                rec.last_error = None
                rec.lifecycle_status = ModelLifecycleStatus.LOADED.value
                rec.version_history.append({
                    "timestamp": now,
                    "actor": "system",
                    "action": "loaded",
                    "version": rec.active_version,
                    "status": "LOADED",
                    "details": "Model artifacts loaded and cached",
                })
            return inferencer

    def get_anomaly_detector(self) -> BaseAnomalyDetector:
        """
        Thread-safe factory retrieving the loaded, validated Autoencoder anomaly inferencer.
        """
        with self._lock:
            if self._anomaly_cache is not None:
                return self._anomaly_cache

            inferencer = AutoencoderAnomalyInferencer(artifact_root=self.artifact_root)
            try:
                inferencer.load()
            except Exception as exc:
                rec = self._records.get("autoencoder")
                if rec is not None:
                    rec.last_error = f"{type(exc).__name__}: {exc}"
                    rec.lifecycle_status = ModelLifecycleStatus.FAILED.value
                    rec.version_history.append({
                        "timestamp": time.time(),
                        "actor": "system",
                        "action": "load_failed",
                        "version": rec.active_version,
                        "status": "FAILED",
                        "details": type(exc).__name__,
                    })
                raise
            self._anomaly_cache = inferencer
            rec = self._records.get("autoencoder")
            if rec is not None:
                now = time.time()
                rec.loaded = True
                rec.loaded_at = now
                rec.last_error = None
                rec.lifecycle_status = ModelLifecycleStatus.LOADED.value
                rec.version_history.append({
                    "timestamp": now,
                    "actor": "system",
                    "action": "loaded",
                    "version": rec.active_version,
                    "status": "LOADED",
                    "details": "Autoencoder artifacts loaded and cached",
                })
            return inferencer

    def load_model(self, model_id: str, actor: str = "system") -> ModelLifecycleRecord:
        """Explicitly loads a registered model into memory."""
        norm_id = self.normalize_model_id(model_id)
        with self._lock:
            if norm_id == "autoencoder":
                self.get_anomaly_detector()
            else:
                self.get_classifier(norm_id)
            rec = self._records[norm_id]
            rec.version_history[-1]["actor"] = actor
            return rec

    def unload_model(self, model_id: str, actor: str = "system") -> ModelLifecycleRecord:
        """Unloads a cached model from memory without deleting disk artifacts."""
        norm_id = self.normalize_model_id(model_id)
        with self._lock:
            if norm_id == "autoencoder":
                self._anomaly_cache = None
            else:
                self._classifier_cache.pop(norm_id, None)
            self.discover_and_register()
            rec = self._records[norm_id]
            rec.loaded = False
            rec.loaded_at = None
            rec.version_history.append({
                "timestamp": time.time(),
                "actor": actor,
                "action": "unloaded",
                "version": rec.active_version,
                "status": rec.lifecycle_status,
                "details": "Model unloaded from memory",
            })
            return rec

    def reload_model(
        self,
        model_id: str,
        version: Optional[str] = None,
        actor: str = "system",
    ) -> ModelLifecycleRecord:
        """
        Safely reloads (or activates a verified version of) a model.
        Validates candidate artifacts in a temporary instance BEFORE replacing the active
        cached model; if candidate validation fails, the existing active model is preserved.
        """
        norm_id = self.normalize_model_id(model_id)
        with self._lock:
            self.discover_and_register()
            rec = self._records[norm_id]

            if version is not None and version not in rec.available_versions:
                err = (
                    f"Requested version '{version}' for '{norm_id}' is not available. "
                    f"Available: {rec.available_versions}"
                )
                rec.version_history.append({
                    "timestamp": time.time(),
                    "actor": actor,
                    "action": "reload_rejected",
                    "version": version,
                    "status": rec.lifecycle_status,
                    "details": "Requested version not available; active model preserved",
                })
                raise ModelVersionError(err)

            candidate = self._instantiate_inferencer(norm_id)
            try:
                candidate.load()
            except Exception as exc:
                # Preserve existing active model if one was already loaded
                rec.last_error = f"Candidate load failed: {type(exc).__name__}"
                rec.version_history.append({
                    "timestamp": time.time(),
                    "actor": actor,
                    "action": "reload_failed",
                    "version": version or rec.active_version,
                    "status": rec.lifecycle_status,
                    "details": f"Candidate validation failed ({type(exc).__name__}); active model preserved",
                })
                raise

            # Atomic swap only after candidate.load() succeeds
            if norm_id == "autoencoder":
                self._anomaly_cache = candidate
            else:
                self._classifier_cache[norm_id] = candidate

            now = time.time()
            rec.loaded = True
            rec.loaded_at = now
            rec.last_error = None
            rec.lifecycle_status = ModelLifecycleStatus.LOADED.value
            rec.version_history.append({
                "timestamp": now,
                "actor": actor,
                "action": "reloaded",
                "version": version or rec.active_version,
                "status": "LOADED",
                "details": "Candidate validated and activated",
            })
            return rec

    def record_evaluation_metadata(
        self,
        model_id: str,
        evaluation_run_id: str,
        dataset_ref: str,
        metrics: Dict[str, Any],
        is_calibrated: bool,
        status: str = "completed",
        evaluated_at: Optional[float] = None,
    ) -> ModelLifecycleRecord:
        """Associates real evaluation run metrics with a registered model."""
        norm_id = self.normalize_model_id(model_id)
        with self._lock:
            self.discover_and_register()
            rec = self._records[norm_id]
            rec.evaluation_metadata = ModelEvaluationMetadata(
                evaluation_run_id=evaluation_run_id,
                model_id=norm_id,
                model_version=rec.active_version,
                dataset_ref=dataset_ref,
                metrics=dict(metrics),
                is_calibrated=is_calibrated,
                evaluated_at=evaluated_at if evaluated_at is not None else time.time(),
                status=status,
            )
            return rec

    def export_all_artifacts(self, export_dir: Optional[Path] = None) -> Dict[str, Dict[str, Path]]:
        """
        Non-destructively copies all model artifacts and manifests to export_dir.
        """
        if export_dir:
            self.artifact_manager.export_root = Path(export_dir)
        return self.artifact_manager.export_artifacts()
