"""
test_ml_integration.py - Integration tests for AutoOps AI ML Log Classification.

Validates:
1. Backward compatibility of analyze_logs() when ML is disabled.
2. Graceful fallback when model artifacts are missing.
3. Accurate ML prediction attachment without altering original log levels.
4. Correct tracking of discrepancies between original and predicted levels.
5. Proper report rendering with the new Section 6 (ML Classification).
"""

import sys
from pathlib import Path
from collections import Counter

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from log_analyzer import (
    load_ml_classifier,
    analyze_logs,
    format_summary_report,
)


def test_load_ml_classifier_missing_dir(tmp_path):
    """
    Verifies that load_ml_classifier returns None gracefully when model
    artifacts do not exist in the specified path.
    """
    empty_dir = tmp_path / "no_models"
    result = load_ml_classifier(empty_dir)
    assert result is None


def test_load_ml_classifier_existing():
    """
    Verifies that load_ml_classifier successfully loads the saved artifacts
    from ml/models/.
    """
    models_dir = PROJECT_ROOT / "ml" / "models"
    result = load_ml_classifier(models_dir)
    assert result is not None
    vectorizer, classifier = result
    assert hasattr(vectorizer, "transform")
    assert hasattr(classifier, "predict")


def test_analyze_logs_backward_compatibility(tmp_path):
    """
    Verifies that analyze_logs() called without enable_ml maintains 100%
    backward compatibility with Phase 1 & 2 return shapes and behaviors.
    """
    sample_log = tmp_path / "sample.log"
    sample_log.write_text(
        "2026-10-16 08:00:01 [INFO] AutoOps service initialized.\n"
        "2026-10-16 08:05:00 [ERROR] Database connection failed: connection pool exhausted\n",
        encoding="utf-8"
    )

    results = analyze_logs(sample_log)

    assert results["file_exists"] is True
    assert results["parsed_entries"] == 2
    assert results["level_counts"]["INFO"] == 1
    assert results["level_counts"]["ERROR"] == 1
    assert results["ml_enabled"] is False
    assert len(results["ml_predictions"]) == 0


def test_analyze_logs_with_ml_enabled(tmp_path):
    """
    Verifies that when enable_ml=True:
    1. Original log levels are preserved in level_counts (NOT overwritten).
    2. ML predictions are generated for each parsed line.
    3. Discrepancies are correctly tracked.
    """
    sample_log = tmp_path / "sample.log"
    # Note: Line 2 intentionally pairs an INFO tag with an error-like message
    # to test discrepancy detection.
    sample_log.write_text(
        "2026-10-16 08:00:01 [INFO] AutoOps service initialized.\n"
        "2026-10-16 08:05:00 [INFO] Database connection failed: connection pool exhausted\n"
        "2026-10-16 08:10:00 [ERROR] Database connection failed: connection pool exhausted\n",
        encoding="utf-8"
    )

    results = analyze_logs(sample_log, enable_ml=True)

    assert results["file_exists"] is True
    assert results["ml_enabled"] is True
    assert results["parsed_entries"] == 3

    # Requirement 8: Original log levels are NOT overridden
    assert results["level_counts"]["INFO"] == 2
    assert results["level_counts"]["ERROR"] == 1

    # Verify ML predictions list
    assert len(results["ml_predictions"]) == 3
    first_pred = results["ml_predictions"][0]
    assert "timestamp" in first_pred
    assert "original_level" in first_pred
    assert "predicted_level" in first_pred
    assert "match" in first_pred

    # Line 2: Original was INFO, but ML model (trained on 'Database connection failed')
    # will predict ERROR, triggering a discrepancy.
    second_pred = results["ml_predictions"][1]
    assert second_pred["original_level"] == "INFO"
    assert second_pred["predicted_level"] == "ERROR"
    assert second_pred["match"] is False

    # Discrepancies list should contain at least line 2
    assert len(results["ml_discrepancies"]) >= 1
    assert results["ml_discrepancies"][0]["message"] == "Database connection failed: connection pool exhausted"


def test_analyze_logs_ml_missing_model_fallback(tmp_path):
    """
    Verifies graceful fallback when enable_ml=True but model directory does not exist.
    """
    sample_log = tmp_path / "sample.log"
    sample_log.write_text(
        "2026-10-16 08:00:01 [INFO] Service initialized.\n",
        encoding="utf-8"
    )

    fake_models_dir = tmp_path / "non_existent_models"
    results = analyze_logs(sample_log, enable_ml=True, models_dir=fake_models_dir)

    # Should not crash, ml_enabled should be False with explanatory status
    assert results["file_exists"] is True
    assert results["ml_enabled"] is False
    assert "Model artifacts not found" in results["ml_status"]
    assert results["parsed_entries"] == 1
    assert results["level_counts"]["INFO"] == 1


def test_format_summary_report_with_ml(tmp_path):
    """
    Verifies that format_summary_report() renders Section 6 when ML classification is active.
    """
    sample_log = tmp_path / "sample.log"
    sample_log.write_text(
        "2026-10-16 08:00:01 [INFO] AutoOps service initialized.\n"
        "2026-10-16 08:05:00 [ERROR] Database connection failed: connection pool exhausted\n",
        encoding="utf-8"
    )

    results = analyze_logs(sample_log, enable_ml=True)
    report_text = format_summary_report(results)

    assert "6. MACHINE LEARNING LOG CLASSIFICATION (AUTOOPS AI)" in report_text
    assert "Status                  : ML Classification Active" in report_text
    assert "Total Messages Scored   : 2" in report_text
    assert "ML Predicted Distribution:" in report_text
