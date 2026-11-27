"""artifact_manager.py - Artifact Management, Packaging, Export & Health Checking.

AutoOps AI – Phase 4.8: Model Saving and Integration Preparation

This module provides:
1. Path resolution relative to project root, with configurable artifact root for testing.
2. Non-destructive artifact packaging and export:
   - Copies existing trained model checkpoints and preprocessor assets into an isolated
     exported_artifacts/ directory without modifying or deleting original files.
3. Declarative manifest generation for all 4 models:
   - Naive Bayes Classifier
   - PyTorch MLP Classifier
   - PyTorch LSTM Classifier
   - Autoencoder Anomaly Detector
4. Safe PyTorch loading with strict weights_only=True enforcement.
5. System-wide artifact health-check and integrity verification.
"""

from pathlib import Path
import shutil
import json
from typing import Dict, Any, List, Optional
import torch
import joblib

from schemas import ModelManifest, ModelHealthStatus, HealthCheckReport

# Resolve project root relative to this file
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ArtifactManager:
    """
    Manages model artifact verification, packaging, non-destructive export,
    and safe loading for AutoOps AI.
    """
    def __init__(self, project_root: Optional[Path] = None, export_root: Optional[Path] = None):
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self.export_root = Path(export_root) if export_root else (self.project_root / "model_integration" / "exported_artifacts")
        self.manifest_dir = self.project_root / "model_integration" / "manifests"
        self.manifest_dir.mkdir(parents=True, exist_ok=True)

    def get_source_paths(self) -> Dict[str, Dict[str, Path]]:
        """Returns the canonical paths of all original model artifacts across completed phases."""
        return {
            "naive_bayes": {
                "model": self.project_root / "ml" / "models" / "log_classifier.joblib",
                "vectorizer": self.project_root / "ml" / "models" / "tfidf_vectorizer.joblib"
            },
            "mlp": {
                "model": self.project_root / "deep_learning" / "log_classification" / "outputs" / "log_classifier_pytorch.pt",
                "preprocessor": self.project_root / "deep_learning" / "log_classification" / "outputs" / "text_preprocessor.joblib"
            },
            "lstm": {
                "model": self.project_root / "deep_learning" / "sequence_learning" / "outputs" / "lstm_log_classifier.pt",
                "vocab": self.project_root / "deep_learning" / "sequence_learning" / "outputs" / "log_vocab.json"
            },
            "autoencoder": {
                "model": self.project_root / "deep_learning" / "anomaly_detection" / "outputs" / "log_autoencoder.pt",
                "vocab": self.project_root / "deep_learning" / "sequence_learning" / "outputs" / "log_vocab.json",
                "threshold": self.project_root / "deep_learning" / "anomaly_detection" / "outputs" / "anomaly_threshold.json",
                "config": self.project_root / "deep_learning" / "anomaly_detection" / "outputs" / "embedding_config.json"
            }
        }

    def verify_artifacts(self) -> HealthCheckReport:
        """
        Inspects all 4 models and returns a comprehensive health check report
        verifying existence, accessibility, and file sizes.
        """
        sources = self.get_source_paths()
        model_statuses = {}
        all_ready = True

        for model_name, files in sources.items():
            missing = []
            sizes = {}
            for role, path in files.items():
                if not path.exists():
                    missing.append(str(path))
                else:
                    sizes[role] = path.stat().st_size

            is_ready = len(missing) == 0
            if not is_ready:
                all_ready = False

            model_statuses[model_name] = ModelHealthStatus(
                model_name=model_name,
                is_ready=is_ready,
                status="READY" if is_ready else "MISSING_ARTIFACTS",
                missing_artifacts=missing,
                file_sizes_bytes=sizes,
                notes="All required assets present on disk." if is_ready else f"Missing {len(missing)} files."
            )

        return HealthCheckReport(all_ready=all_ready, models=model_statuses)

    def create_manifests(self) -> Dict[str, ModelManifest]:
        """
        Generates and saves declarative self-describing manifests for each model
        into model_integration/manifests/.
        """
        manifests = {
            "naive_bayes": ModelManifest(
                model_name="NaiveBayesLogClassifier",
                model_version="1.0.0",
                task_type="multiclass_classification",
                framework="scikit-learn",
                architecture="MultinomialNB",
                input_dim=59,
                num_classes=3,
                classes=["ERROR", "INFO", "WARNING"],
                preprocessing_type="tfidf_vectorizer",
                created_date="Phase 3",
                training_context="Trained on authentic log_dataset.csv records",
                artifact_files={
                    "model": "ml/models/log_classifier.joblib",
                    "vectorizer": "ml/models/tfidf_vectorizer.joblib"
                },
                hyperparameters={"alpha": 1.0, "fit_prior": True}
            ),
            "mlp": ModelManifest(
                model_name="LogClassifierMLP",
                model_version="1.0.0",
                task_type="multiclass_classification",
                framework="pytorch",
                architecture="Linear(59, 16) -> Tanh -> Dropout(0.2) -> Linear(16, 3)",
                input_dim=59,
                num_classes=3,
                classes=["INFO", "WARNING", "ERROR"],
                preprocessing_type="LogTextPreprocessor (TF-IDF FloatTensor)",
                created_date="Phase 4.4",
                training_context="25 training samples, early stopping on 6 validation samples",
                artifact_files={
                    "model": "deep_learning/log_classification/outputs/log_classifier_pytorch.pt",
                    "preprocessor": "deep_learning/log_classification/outputs/text_preprocessor.joblib"
                },
                hyperparameters={"hidden_dim": 16, "dropout_p": 0.20}
            ),
            "lstm": ModelManifest(
                model_name="LogClassifierLSTM",
                model_version="1.0.0",
                task_type="multiclass_classification",
                framework="pytorch",
                architecture="Embedding(164, 32) -> LSTM(32, 24) -> Dropout(0.3) -> Linear(24, 3)",
                input_dim=12,
                num_classes=3,
                classes=["INFO", "WARNING", "ERROR"],
                preprocessing_type="TokenSequence (LogTokenizer + Vocabulary + Pad/Truncate)",
                created_date="Phase 4.5",
                training_context="25 training samples, early stopping on 6 validation samples",
                artifact_files={
                    "model": "deep_learning/sequence_learning/outputs/lstm_log_classifier.pt",
                    "vocab": "deep_learning/sequence_learning/outputs/log_vocab.json"
                },
                hyperparameters={"embedding_dim": 32, "hidden_dim": 24, "max_len": 12, "dropout_p": 0.30}
            ),
            "autoencoder": ModelManifest(
                model_name="LogAutoencoder",
                model_version="1.0.0",
                task_type="unsupervised_anomaly_detection",
                framework="pytorch",
                architecture="Linear(32, 20) -> Tanh -> Bottleneck(8) -> Linear(20, 32)",
                input_dim=32,
                num_classes=None,
                classes=["NORMAL", "ANOMALY"],
                preprocessing_type="Deterministic Gaussian Random Projection (R in R^164x32)",
                created_date="Phase 4.6",
                training_context="Trained strictly on 9 normal INFO logs; OOF cross-validation baseline",
                artifact_files={
                    "model": "deep_learning/anomaly_detection/outputs/log_autoencoder.pt",
                    "vocab": "deep_learning/sequence_learning/outputs/log_vocab.json",
                    "threshold": "deep_learning/anomaly_detection/outputs/anomaly_threshold.json",
                    "config": "deep_learning/anomaly_detection/outputs/embedding_config.json"
                },
                hyperparameters={"hidden_dim": 20, "latent_dim": 8, "dropout_p": 0.10}
            )
        }

        for key, manifest in manifests.items():
            manifest_file = self.manifest_dir / f"{key}_manifest.json"
            with open(manifest_file, "w", encoding="utf-8") as f:
                json.dump(manifest.to_dict(), f, indent=2)

        return manifests

    def export_artifacts(self) -> Dict[str, Dict[str, Path]]:
        """
        Non-destructively copies all model checkpoints and preprocessors to the
        isolated export_root directory, preserving original files completely.
        """
        self.export_root.mkdir(parents=True, exist_ok=True)
        sources = self.get_source_paths()
        exported_map = {}

        for model_key, files in sources.items():
            target_sub = self.export_root / model_key
            target_sub.mkdir(parents=True, exist_ok=True)
            exported_map[model_key] = {}

            for role, src_path in files.items():
                if src_path.exists():
                    dest_path = target_sub / src_path.name
                    shutil.copy2(src_path, dest_path)
                    exported_map[model_key][role] = dest_path

        # Export manifests as well
        manifests = self.create_manifests()
        for key, manifest in manifests.items():
            man_dest = self.export_root / key / f"{key}_manifest.json"
            with open(man_dest, "w", encoding="utf-8") as f:
                json.dump(manifest.to_dict(), f, indent=2)

        return exported_map

    @staticmethod
    def safe_load_torch(checkpoint_path: Path, device: torch.device) -> Any:
        """
        Loads PyTorch checkpoint strictly with weights_only=True to prevent
        arbitrary code execution vulnerabilities.
        """
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"PyTorch checkpoint not found at: {path}")

        return torch.load(path, weights_only=True, map_location=device)

    @staticmethod
    def safe_load_joblib(artifact_path: Path) -> Any:
        """
        Loads trusted local Joblib serialized artifacts (e.g. Scikit-Learn estimators/preprocessors).
        """
        path = Path(artifact_path)
        if not path.exists():
            raise FileNotFoundError(f"Joblib artifact not found at: {path}")

        return joblib.load(path)
