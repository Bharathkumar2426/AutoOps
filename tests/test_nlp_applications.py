"""test_nlp_applications.py - Comprehensive Unit & Integration Tests for Subphase 5.8.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.8)

Verifies:
1. Log Classification Adapter: Heuristic and neural options, malformed input safety, confidence format.
2. Error Analyzer: Evidence extraction (exceptions, IPs, durations, file/line), diagnostic interpretation, investigation checklists.
3. Error Similarity Search: TF-IDF cosine ranking, top-k limits, empty input safety, category filtering.
4. NLP-Powered Log Search: Keyword and TF-IDF search, category/severity filtering, empty query handling.
5. Error Prioritization: Evidence-based scoring, P1-P4 triage levels, recurrence handling, explainable factor outputs.
6. Unified AutoOps NLP Pipeline: Single and batch log processing, search integration, modularity.
7. Report Generation & End-to-End: JSON formatting, required executive summary fields, safe serialization.
"""

from pathlib import Path
import json
import pytest
import numpy as np

from nlp.applications.log_classifier import AdaptiveLogClassifier
from nlp.applications.error_analyzer import ErrorAnalyzer, ErrorAnalysisResult
from nlp.applications.similarity_search import ErrorSimilaritySearch
from nlp.applications.nlp_log_search import NLPLogSearchEngine
from nlp.applications.error_prioritizer import ErrorPrioritizer, PrioritizationResult
from nlp.applications.nlp_pipeline import AutoOpsNLPPipeline
from nlp.applications.report_generator import NLPReportGenerator
from nlp.applications.demo_applications import run_autoops_nlp_demonstration, REPRESENTATIVE_LOGS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "nlp" / "datasets" / "log_nlp_dataset.csv"


# ============================================================================
# 1. Log Classification Adapter Tests
# ============================================================================
class TestAdaptiveLogClassifier:
    """Verifies multi-model classification interface and safety."""

    def test_heuristic_classification_categories(self):
        clf = AdaptiveLogClassifier(model_type="heuristic")

        db_res = clf.predict("Database connection pool exhausted at 10.0.1.25:5432")
        assert db_res["category"] == "Database"
        assert db_res["confidence"] > 0.0
        assert "probabilities" in db_res

        sec_res = clf.predict("Security sandbox violation: unauthorized access token invalid")
        assert sec_res["category"] == "Security"

        net_res = clf.predict("HTTP 504 Gateway Timeout: connection refused to upstream")
        assert net_res["category"] == "Network"

    def test_educational_bert_classifier_predict(self):
        clf = AdaptiveLogClassifier(model_type="educational_bert")
        res = clf.predict("Out of memory on worker node")
        assert "category" in res
        assert 0 <= res["category_id"] < 5
        assert 0.0 <= res["confidence"] <= 1.0

    def test_invalid_model_type_raises_error(self):
        with pytest.raises(ValueError, match="Unknown model_type"):
            AdaptiveLogClassifier(model_type="non_existent_model_architecture")

    def test_empty_message_handling(self):
        clf = AdaptiveLogClassifier(model_type="heuristic")
        res = clf.predict("")
        assert res["category"] == "Unknown"
        assert res["confidence"] == 0.0

    def test_predict_batch(self):
        clf = AdaptiveLogClassifier(model_type="heuristic")
        results = clf.predict_batch(["Database error", "Network drop", "OOM killed"])
        assert len(results) == 3


# ============================================================================
# 2. Error Analyzer Tests
# ============================================================================
class TestErrorAnalyzer:
    """Verifies evidence extraction, interpretation, and investigation checklists."""

    def test_evidence_extraction(self):
        analyzer = ErrorAnalyzer()
        raw = "Unhandled NullPointerException at com.autoops.service.PaymentProcessor.java:142 on 10.0.1.50:8080 after 4500ms"
        result = analyzer.analyze(raw)

        assert isinstance(result, ErrorAnalysisResult)
        evidence = result.observed_evidence

        assert "NullPointerException" in evidence["exceptions"]
        assert any("PaymentProcessor.java:142" in f for f in evidence["file_references"])
        assert any("10.0.1.50:8080" in ep for ep in evidence["ip_endpoints"])
        assert any("4500ms" in d for d in evidence["durations"])
        assert len(result.suggested_investigation_steps) > 0
        assert "root-cause certainty" in result.disclaimer

    def test_domain_indicators_and_interpretation(self):
        analyzer = ErrorAnalyzer()
        res_db = analyzer.analyze("Database connection pool exhausted: 20 of 20 connections in use")
        assert res_db.category == "Database"
        assert "pool" in res_db.possible_interpretation.lower()
        assert any("max_connections" in step for step in res_db.suggested_investigation_steps)

        res_sec = analyzer.analyze("Security authorization failed: invalid token signature")
        assert res_sec.category == "Security"
        assert any("credentials" in step or "token" in step for step in res_sec.suggested_investigation_steps)

    def test_empty_message_analysis(self):
        analyzer = ErrorAnalyzer()
        result = analyzer.analyze("   ")
        assert result.category == "Unknown"
        assert "Empty" in result.observed_evidence["error"]


# ============================================================================
# 3. Similarity Search Tests
# ============================================================================
class TestErrorSimilaritySearch:
    """Verifies TF-IDF similarity calculation and historical error retrieval."""

    def test_similarity_ranking(self):
        corpus = [
            {"log_id": "L1", "raw_message": "Database connection pool exhausted", "category": "Database"},
            {"log_id": "L2", "raw_message": "HTTP 502 Bad Gateway timeout", "category": "Network"},
            {"log_id": "L3", "raw_message": "Unauthorized access token invalid", "category": "Security"},
        ]
        search = ErrorSimilaritySearch(historical_logs=corpus)

        results = search.find_similar("Database connection pool full", top_k=2)
        assert len(results) > 0
        # Best match should be L1
        assert results[0]["log_id"] == "L1"
        assert results[0]["similarity_score"] > 0.3
        assert results[0]["match_rank"] == 1

    def test_empty_query_returns_empty_list(self):
        corpus = [{"log_id": "L1", "raw_message": "Database error", "category": "Database"}]
        search = ErrorSimilaritySearch(historical_logs=corpus)
        assert search.find_similar("") == []
        assert search.find_similar("   ") == []

    def test_category_filtering(self):
        corpus = [
            {"log_id": "L1", "raw_message": "Database timeout after 5000ms", "category": "Database"},
            {"log_id": "L2", "raw_message": "Network timeout after 5000ms", "category": "Network"},
        ]
        search = ErrorSimilaritySearch(historical_logs=corpus)

        results = search.find_similar("timeout 5000ms", top_k=2, category_filter="Database")
        assert len(results) == 1
        assert results[0]["log_id"] == "L1"


# ============================================================================
# 4. NLP Log Search Engine Tests
# ============================================================================
class TestNLPLogSearchEngine:
    """Verifies keyword search and TF-IDF relevance ranking."""

    def test_search_and_metadata_filtering(self):
        logs = [
            {"log_id": "L1", "raw_message": "Postgres database deadlock detected", "category": "Database", "severity": "CRITICAL"},
            {"log_id": "L2", "raw_message": "Database connection pool timeout", "category": "Database", "severity": "ERROR"},
            {"log_id": "L3", "raw_message": "Gateway timeout 504 on upstream", "category": "Network", "severity": "CRITICAL"},
        ]
        engine = NLPLogSearchEngine(logs=logs)

        # Search for database errors with CRITICAL severity
        results = engine.search(query="database", severity="CRITICAL", limit=5)
        assert len(results) == 1
        assert results[0]["log_id"] == "L1"

    def test_empty_query_returns_metadata_candidates(self):
        logs = [
            {"log_id": "L1", "raw_message": "Log 1", "category": "Database", "severity": "ERROR"},
            {"log_id": "L2", "raw_message": "Log 2", "category": "Security", "severity": "ERROR"},
        ]
        engine = NLPLogSearchEngine(logs=logs)

        results = engine.search(query="", category="Database", limit=5)
        assert len(results) == 1
        assert results[0]["log_id"] == "L1"


# ============================================================================
# 5. Error Prioritizer Tests
# ============================================================================
class TestErrorPrioritizer:
    """Verifies evidence-based priority assignment and factor transparency."""

    def test_critical_triage_triggers(self):
        prio = ErrorPrioritizer()

        # OOM + CRITICAL severity + high recurrence
        res = prio.prioritize(
            message="Out of memory: process killed by OOM killer",
            severity="CRITICAL",
            occurrences=15
        )
        assert res.priority == "P1_CRITICAL"
        assert res.priority_score >= 5.0
        assert len(res.contributing_factors) >= 3
        assert len(res.decision_rules) >= 3

    def test_routine_success_low_priority(self):
        prio = ErrorPrioritizer()
        res = prio.prioritize(
            message="Routine health check passed successfully",
            severity="INFO",
            occurrences=1
        )
        assert res.priority == "P4_LOW"
        assert any("Routine" in f for f in res.contributing_factors)

    def test_moderate_warning_priority(self):
        prio = ErrorPrioritizer()
        res = prio.prioritize(
            message="Temporary request latency warning",
            severity="WARN",
            occurrences=1
        )
        assert res.priority in ("P3_MEDIUM", "P4_LOW")


# ============================================================================
# 6. Unified NLP Pipeline Tests
# ============================================================================
class TestAutoOpsNLPPipeline:
    """Verifies full orchestration pipeline."""

    def test_single_log_processing(self):
        pipeline = AutoOpsNLPPipeline(classifier_type="heuristic")
        res = pipeline.process_log(
            message="Database connection pool exhausted at 10.0.1.25:5432 after 4120ms",
            severity="CRITICAL",
            occurrences=5
        )

        assert "original_message" in res
        assert "preprocessed_message" in res
        assert res["classification"]["category"] == "Database"
        assert res["prioritization"]["priority"] in ("P1_CRITICAL", "P2_HIGH")
        assert len(res["error_analysis"]["observed_evidence"]["ip_endpoints"]) > 0

    def test_batch_processing(self):
        pipeline = AutoOpsNLPPipeline(classifier_type="heuristic")
        batch = [
            {"message": "Database deadlock detected", "severity": "CRITICAL"},
            {"message": "Security sandbox violation", "severity": "CRITICAL"},
            "Informational health check passed"
        ]
        results = pipeline.process_batch(batch, find_similar=False)
        assert len(results) == 3
        assert results[0]["classification"]["category"] == "Database"
        assert results[1]["classification"]["category"] == "Security"


# ============================================================================
# 7. Report Generation & End-to-End Tests
# ============================================================================
class TestReportGenerationAndE2E:
    """Verifies report structure, JSON serialization, and end-to-end execution."""

    def test_report_builder_structure(self, tmp_path):
        pipeline = AutoOpsNLPPipeline(classifier_type="heuristic")
        results = pipeline.process_batch(REPRESENTATIVE_LOGS[:3], find_similar=False)

        report = NLPReportGenerator.build_report(results, title="Unit Test Report")
        assert "metadata" in report
        assert "executive_summary" in report
        assert "actionable_investigation_items" in report
        assert "detailed_incident_analyses" in report
        assert report["metadata"]["total_logs_analyzed"] == 3

        # Test safe JSON save
        out_file = tmp_path / "test_report.json"
        saved = NLPReportGenerator.save_json(report, out_file, overwrite=True)
        assert saved.exists()

        # Re-load and verify
        with open(saved, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["metadata"]["total_logs_analyzed"] == 3

    @pytest.mark.skipif(not DATASET_PATH.exists(), reason="Dataset file not found")
    def test_end_to_end_demonstration_runner(self, tmp_path):
        out_demo = tmp_path / "demo_report.json"
        demo_report = run_autoops_nlp_demonstration(
            dataset_path=DATASET_PATH,
            output_path=out_demo
        )

        assert demo_report["metadata"]["total_logs_analyzed"] == 6
        assert out_demo.exists()
        assert "search_demonstrations" in demo_report
        assert len(demo_report["search_demonstrations"]) > 0
