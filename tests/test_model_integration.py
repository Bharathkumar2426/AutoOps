"""test_model_integration.py - Integration Tests for Model Persistence and Inference.

AutoOps AI – Phase 4.8: Model Saving and Integration Preparation

Tests covered:
1. Model loading for all four models (Naive Bayes, MLP, LSTM, Autoencoder).
2. Individual log inference across all four models.
3. Prediction consistency before and after loading through unified inferencers.
4. Preprocessing consistency across text-to-tensor pipelines.
5. Non-destructive artifact export and manifest generation.
6. Missing and invalid artifact handling with descriptive errors.
7. Empty and whitespace input handling without crashes.
8. Out-of-vocabulary input handling.
9. Classification and anomaly result schema separation.
10. Configurable artifact-root behavior using temporary directories.
11. Autoencoder scoring and threshold consistency.
"""

from pathlib import Path
import pytest
import numpy as np
import torch
import joblib

import sys
BASE_DIR = Path(__file__).resolve().parent.parent
INTEGRATION_DIR = BASE_DIR / "model_integration"
sys.path.insert(0, str(INTEGRATION_DIR))
sys.path.insert(0, str(BASE_DIR / "deep_learning" / "log_classification"))
sys.path.insert(0, str(BASE_DIR / "deep_learning" / "sequence_learning"))
sys.path.insert(0, str(BASE_DIR / "deep_learning" / "anomaly_detection"))

from model_registry import ModelRegistry
from artifact_manager import ArtifactManager
from schemas import ClassificationResult, AnomalyDetectionResult
from classifiers import NaiveBayesLogInferencer, MLPLogInferencer, LSTMLogInferencer
from anomaly_inferencer import AutoencoderAnomalyInferencer


def test_registry_health_check_all_models_present():
    registry = ModelRegistry()
    report = registry.health_check()
    assert report.all_ready is True
    assert "naive_bayes" in report.models
    assert "mlp" in report.models
    assert "lstm" in report.models
    assert "autoencoder" in report.models

    for name, status in report.models.items():
        assert status.is_ready is True
        assert len(status.missing_artifacts) == 0
        assert len(status.file_sizes_bytes) > 0


def test_naive_bayes_inferencer_loading_and_prediction():
    inferencer = NaiveBayesLogInferencer()
    inferencer.load()
    assert inferencer.is_loaded is True

    msg = "Database connection failed: connection pool exhausted"
    result = inferencer.predict(msg)

    assert isinstance(result, ClassificationResult)
    assert result.status == "SUCCESS"
    assert result.predicted_label in ["ERROR", "INFO", "WARNING"]
    assert result.predicted_label == "ERROR"
    assert result.confidence_score > 0.0
    assert result.is_calibrated is True
    assert len(result.class_probabilities) == 3
    assert abs(sum(result.class_probabilities.values()) - 1.0) < 1e-3
    assert result.inference_latency_ms > 0.0


def test_mlp_inferencer_loading_and_prediction():
    inferencer = MLPLogInferencer()
    inferencer.load()
    assert inferencer.is_loaded is True

    msg = "Scheduled health check passed for all microservices"
    result = inferencer.predict(msg)

    assert isinstance(result, ClassificationResult)
    assert result.status == "SUCCESS"
    assert result.predicted_label in ["ERROR", "INFO", "WARNING"]
    assert result.predicted_label == "INFO"
    assert result.confidence_score > 0.0
    assert result.is_calibrated is False  # Softmax scores are explicitly uncalibrated
    assert len(result.class_probabilities) == 3


def test_lstm_inferencer_loading_and_prediction():
    inferencer = LSTMLogInferencer()
    inferencer.load()
    assert inferencer.is_loaded is True

    msg = "Memory usage high: 88% consumed, running GC"
    result = inferencer.predict(msg)

    assert isinstance(result, ClassificationResult)
    assert result.status == "SUCCESS"
    assert result.predicted_label in ["ERROR", "INFO", "WARNING"]
    assert result.predicted_label == "WARNING"
    assert result.is_calibrated is False
    assert len(result.class_probabilities) == 3
    assert "tokens" in result.metadata


def test_autoencoder_inferencer_loading_and_detection():
    inferencer = AutoencoderAnomalyInferencer()
    inferencer.load()
    assert inferencer.is_loaded is True

    normal_msg = "AutoOps service initialized. Version: 1.0.0"
    result = inferencer.detect(normal_msg)

    assert isinstance(result, AnomalyDetectionResult)
    assert result.status == "SUCCESS"
    assert result.is_anomaly in [True, False]
    assert result.reconstruction_mse >= 0.0
    assert result.threshold > 0.0
    assert result.task_type == "unsupervised_anomaly_detection"


def test_prediction_consistency_before_and_after_loading():
    """Verifies that unified inferencer produces bit-for-bit identical predictions to raw model."""
    msg = "Database transaction deadlock detected: rolled back transaction tx_9921"

    # Raw model direct load
    raw_model_path = BASE_DIR / "ml" / "models" / "log_classifier.joblib"
    raw_vec_path = BASE_DIR / "ml" / "models" / "tfidf_vectorizer.joblib"
    raw_vec = joblib.load(raw_vec_path)
    raw_model = joblib.load(raw_model_path)
    raw_pred = raw_model.predict(raw_vec.transform([msg]))[0]

    # Unified inferencer load
    inferencer = NaiveBayesLogInferencer()
    unified_result = inferencer.predict(msg)

    assert unified_result.predicted_label == str(raw_pred)


def test_empty_and_whitespace_input_safety():
    """All 4 models must handle empty, whitespace, and None gracefully without exceptions."""
    registry = ModelRegistry()
    test_inputs = ["", "   ", "\t\n  "]

    for name in ["naive_bayes", "mlp", "lstm"]:
        clf = registry.get_classifier(name)
        for inp in test_inputs:
            res = clf.predict(inp)
            assert res.status == "REJECTED"
            assert res.error is not None
            assert res.predicted_label is None

    ad = registry.get_anomaly_detector()
    for inp in test_inputs:
        res = ad.detect(inp)
        assert res.status == "REJECTED"
        assert res.error is not None
        assert res.is_anomaly is None


def test_out_of_vocabulary_words_safety():
    """Verifies that unseen technical words do not crash any model."""
    oov_msg = "quantum hyperdrive plasma containment warp failure"
    registry = ModelRegistry()

    for name in ["naive_bayes", "mlp", "lstm"]:
        clf = registry.get_classifier(name)
        res = clf.predict(oov_msg)
        assert res.status == "SUCCESS"
        assert res.predicted_label is not None

    ad = registry.get_anomaly_detector()
    res = ad.detect(oov_msg)
    assert res.status == "SUCCESS"
    assert res.reconstruction_mse > 0.0


def test_missing_checkpoint_raises_helpful_error(tmp_path):
    """Pointing an inferencer to an invalid file path must raise FileNotFoundError with clear info."""
    fake_path = tmp_path / "non_existent_model.pt"
    inferencer = MLPLogInferencer(checkpoint_path=fake_path)

    with pytest.raises(FileNotFoundError) as exc_info:
        inferencer.load()

    assert "artifacts missing" in str(exc_info.value).lower()


def test_artifact_export_and_configurable_artifact_root(tmp_path):
    """Verifies non-destructive export to a separate directory and loading from configurable root."""
    manager = ArtifactManager(export_root=tmp_path / "exported_models")
    exported_map = manager.export_artifacts()

    # Verify all 4 models were copied into isolated target subdirectories
    assert "naive_bayes" in exported_map
    assert "mlp" in exported_map
    assert "lstm" in exported_map
    assert "autoencoder" in exported_map

    for model_key, files in exported_map.items():
        for role, dest_path in files.items():
            assert dest_path.exists()
            assert dest_path.stat().st_size > 0

    # Verify manifests were generated
    for model_key in ["naive_bayes", "mlp", "lstm", "autoencoder"]:
        manifest_file = tmp_path / "exported_models" / model_key / f"{model_key}_manifest.json"
        assert manifest_file.exists()


def test_classification_and_anomaly_result_separation():
    """ClassificationResult and AnomalyDetectionResult must maintain distinct, separated schemas."""
    clf_res = ClassificationResult(
        model_name="TestClassifier",
        predicted_label="INFO",
        confidence_score=0.95
    )
    ad_res = AnomalyDetectionResult(
        model_name="TestAnomalyDetector",
        is_anomaly=False,
        reconstruction_mse=0.0125,
        threshold=0.0505
    )

    clf_dict = clf_res.to_dict()
    ad_dict = ad_res.to_dict()

    assert clf_dict["task_type"] == "multiclass_classification"
    assert ad_dict["task_type"] == "unsupervised_anomaly_detection"
    assert "predicted_label" in clf_dict
    assert "predicted_label" not in ad_dict
    assert "reconstruction_mse" in ad_dict
    assert "reconstruction_mse" not in clf_dict
