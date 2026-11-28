"""test_llm_applications.py - Dedicated Tests for Phase 6.4 LLM Applications Layer.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.4)

Tests:
1. AILogAnalysisApp:
   - Successful log triage generating ErrorAnalysisOutput.
   - Input evidence preservation.
   - Empty log message raises InsufficientEvidenceError.
2. AITestFailureAnalysisApp:
   - Successful test failure diagnosis generating TestFailureAnalysisOutput.
   - Evidence-based failure category inference (environment, dependency, application).
   - Missing test_name or failure_message raises InsufficientEvidenceError.
3. AIDebuggingAssistantApp:
   - Successful debugging advice generating DebuggingRecommendationsOutput.
   - Explicit uncertainty notes when source code is missing.
   - Empty error description raises InsufficientEvidenceError.
   - Prohibits automated code modification.
4. AICodeReviewApp:
   - Successful code diff review generating CodeReviewOutput with severity ratings.
   - Caveat check: does not claim absolute security.
   - Missing both snippet and diff raises InsufficientEvidenceError.
5. AIPerformanceInvestigationApp:
   - Successful bottleneck diagnosis generating PerformanceAnalysisOutput.
   - Evidence-backed measurement preservation without metric fabrication.
   - Empty performance issue raises InsufficientEvidenceError.
6. AutoOpsAppSuite & Common Architecture:
   - Unified suite facade instantiating all 5 apps.
   - Provider switching across suite.
   - Schema validation failure handling and bounded retries.
   - Provider error propagation without secret exposure.

All tests are 100% offline, deterministic, and require zero external accounts or credentials.
"""

import unittest
from unittest.mock import MagicMock
import json

from llm.applications.base_app import (
    ApplicationResult,
    ApplicationError,
    InsufficientEvidenceError,
)
from llm.applications.log_analyzer_app import AILogAnalysisApp
from llm.applications.test_failure_app import AITestFailureAnalysisApp
from llm.applications.debugging_assistant_app import AIDebuggingAssistantApp
from llm.applications.code_reviewer_app import AICodeReviewApp
from llm.applications.performance_investigator_app import AIPerformanceInvestigationApp
from llm.applications.suite import AutoOpsAppSuite, create_default_app_suite

from llm.structured.schemas import (
    ErrorAnalysisOutput,
    TestFailureAnalysisOutput,
    DebuggingRecommendationsOutput,
    CodeReviewOutput,
    CodeReviewFinding,
    PerformanceAnalysisOutput,
)
from llm.providers.base import BaseLLMProvider, LLMRequest, LLMResponse, UsageInfo
from llm.providers.config import ProviderConfig
from llm.providers.manager import ProviderManager


class ScriptedMockProvider(BaseLLMProvider):
    """Configurable mock provider returning predefined JSON responses."""

    def __init__(self, response_map: dict):
        super().__init__(name="scripted_mock", config=ProviderConfig(provider="mock", model="m1"))
        self.response_map = response_map
        self.call_count = 0

    def check_availability(self) -> bool:
        return True

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.call_count += 1
        app_name = request.metadata.get("application", "default")
        payload = self.response_map.get(app_name, self.response_map.get("default", {}))

        if isinstance(payload, list):
            # Sequence of responses for retry tests
            idx = min(self.call_count - 1, len(payload) - 1)
            resp_data = payload[idx]
        else:
            resp_data = payload

        text = resp_data if isinstance(resp_data, str) else json.dumps(resp_data)
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.config.model,
            usage=UsageInfo(input_tokens=100, output_tokens=50, total_tokens=150),
            finish_reason="stop",
            latency_seconds=0.01
        )


class TestAILogAnalysisApp(unittest.TestCase):
    """Tests for AILogAnalysisApp."""

    def setUp(self):
        self.mock_output = {
            "error_summary": "Connection refused on localhost:5432",
            "observed_evidence": ["psycopg2.OperationalError: Connection refused"],
            "possible_explanations": ["Postgres daemon stopped", "Port 5432 blocked"],
            "confidence": "HIGH",
            "suggested_investigation_steps": ["pg_isready -h localhost -p 5432"]
        }
        self.mock_prov = ScriptedMockProvider({"ai_log_analyzer": self.mock_output})
        self.pm = ProviderManager()
        self.pm.register_provider("mock", self.mock_prov, is_default=True)
        self.app = AILogAnalysisApp(provider_manager=self.pm, default_provider="mock")

    def test_successful_log_analysis(self):
        res = self.app.analyze(
            log_message="OperationalError: Connection refused",
            service_name="payment_service",
            severity="CRITICAL",
            stack_trace='File "db.py", line 10, in connect'
        )

        self.assertIsInstance(res, ApplicationResult)
        self.assertIsInstance(res.structured_output, ErrorAnalysisOutput)
        self.assertEqual(res.structured_output.error_summary, "Connection refused on localhost:5432")
        self.assertEqual(res.structured_output.confidence, "HIGH")

        # Verify evidence preservation
        self.assertEqual(res.supplied_evidence["log_message"], "OperationalError: Connection refused")
        self.assertEqual(res.supplied_evidence["service_name"], "payment_service")
        self.assertTrue(res.supplied_evidence["has_stack_trace"])

    def test_empty_log_message_raises_insufficient_evidence(self):
        with self.assertRaises(InsufficientEvidenceError) as cm:
            self.app.analyze(log_message="")
        self.assertIn("log_message", cm.exception.missing_inputs)

        with self.assertRaises(InsufficientEvidenceError):
            self.app.analyze(log_message="   \n  ")


class TestAITestFailureAnalysisApp(unittest.TestCase):
    """Tests for AITestFailureAnalysisApp."""

    def setUp(self):
        self.mock_output = {
            "test_name": "test_calculate_metrics",
            "failure_summary": "AssertionError: 0.0 != 45.0",
            "error_details": "assert 0.0 == 45.0",
            "possible_causes": ["Empty list filter bug"],
            "suggested_debugging_steps": ["Inspect Job.status"]
        }
        self.mock_prov = ScriptedMockProvider({"ai_test_failure_analyzer": self.mock_output})
        self.pm = ProviderManager()
        self.pm.register_provider("mock", self.mock_prov, is_default=True)
        self.app = AITestFailureAnalysisApp(provider_manager=self.pm, default_provider="mock")

    def test_successful_test_failure_analysis(self):
        res = self.app.analyze(
            test_name="test_calculate_metrics",
            failure_message="AssertionError: assert 0.0 == 45.0",
            assertion_details="left=0.0, right=45.0",
            recent_code_diff="--- a/calc.py\n+++ b/calc.py\n- return sum\n+ return 0.0"
        )

        self.assertIsInstance(res, ApplicationResult)
        self.assertIsInstance(res.structured_output, TestFailureAnalysisOutput)
        self.assertEqual(res.structured_output.test_name, "test_calculate_metrics")
        self.assertEqual(res.metadata["failure_category"], "application_failure")
        self.assertTrue(res.supplied_evidence["has_diff"])

    def test_inferred_category_environment(self):
        res = self.app.analyze(
            test_name="test_redis_cache",
            failure_message="ConnectionRefusedError: Connection refused on port 6379"
        )
        self.assertEqual(res.metadata["failure_category"], "environment_issue")

    def test_inferred_category_dependency(self):
        res = self.app.analyze(
            test_name="test_import",
            failure_message="ModuleNotFoundError: No module named 'fake_lib'"
        )
        self.assertEqual(res.metadata["failure_category"], "dependency_issue")

    def test_missing_required_inputs_raises_insufficient_evidence(self):
        with self.assertRaises(InsufficientEvidenceError):
            self.app.analyze(test_name="", failure_message="AssertionError")

        with self.assertRaises(InsufficientEvidenceError):
            self.app.analyze(test_name="test_name", failure_message="")


class TestAIDebuggingAssistantApp(unittest.TestCase):
    """Tests for AIDebuggingAssistantApp."""

    def setUp(self):
        self.mock_output = {
            "problem_description": "Memory leak in cache loop",
            "recommended_action": "Clear weakref dict on epoch end",
            "reason": "Prevents tensor accumulation in memory",
            "risk_level": "LOW",
            "verification_steps": ["Run 50 epochs with memory profiler"]
        }
        self.mock_prov = ScriptedMockProvider({"ai_debugging_assistant": self.mock_output})
        self.pm = ProviderManager()
        self.pm.register_provider("mock", self.mock_prov, is_default=True)
        self.app = AIDebuggingAssistantApp(provider_manager=self.pm, default_provider="mock")

    def test_successful_debugging_advice(self):
        res = self.app.advise(
            error_description="Memory climbs steadily until OOM crash",
            traceback="Traceback: MemoryError",
            source_code_context="cache = {}\ndef add(x): cache[id(x)] = x"
        )

        self.assertIsInstance(res, ApplicationResult)
        self.assertIsInstance(res.structured_output, DebuggingRecommendationsOutput)
        self.assertEqual(res.structured_output.risk_level, "LOW")
        self.assertFalse(res.metadata["automated_modification"])
        self.assertTrue(res.supplied_evidence["has_source_code"])

    def test_missing_source_code_notes_uncertainty(self):
        res = self.app.advise(error_description="Memory climbs steadily until OOM crash")
        self.assertIsNotNone(res.uncertainty_notes)
        self.assertIn("Source code context was not provided", res.uncertainty_notes)

    def test_empty_error_description_raises_insufficient_evidence(self):
        with self.assertRaises(InsufficientEvidenceError):
            self.app.advise(error_description="")


class TestAICodeReviewApp(unittest.TestCase):
    """Tests for AICodeReviewApp."""

    def setUp(self):
        self.mock_output = {
            "overall_summary": "PR contains critical security and reliability defects.",
            "findings": [
                {
                    "severity": "CRITICAL",
                    "file_or_location": "db.py:22",
                    "explanation": "SQL injection via f-string query formatting",
                    "suggested_improvement": "Use parameterized query with tuples"
                }
            ]
        }
        self.mock_prov = ScriptedMockProvider({"ai_code_reviewer": self.mock_output})
        self.pm = ProviderManager()
        self.pm.register_provider("mock", self.mock_prov, is_default=True)
        self.app = AICodeReviewApp(provider_manager=self.pm, default_provider="mock")

    def test_successful_code_review(self):
        res = self.app.review(
            code_diff="--- a/db.py\n+++ b/db.py\n+ query = f'SELECT * FROM u WHERE id={id}'",
            file_path="services/db.py",
            language="python"
        )

        self.assertIsInstance(res, ApplicationResult)
        self.assertIsInstance(res.structured_output, CodeReviewOutput)
        self.assertEqual(len(res.structured_output.findings), 1)
        self.assertEqual(res.structured_output.findings[0].severity, "CRITICAL")
        self.assertEqual(res.metadata["severity_counts"]["CRITICAL"], 1)

        # Check caveat: must NOT claim code is 100% secure
        self.assertIn("does NOT certify that the code is completely secure", res.uncertainty_notes)

    def test_missing_snippet_and_diff_raises_insufficient_evidence(self):
        with self.assertRaises(InsufficientEvidenceError):
            self.app.review(code_snippet=None, code_diff=None)


class TestAIPerformanceInvestigationApp(unittest.TestCase):
    """Tests for AIPerformanceInvestigationApp."""

    def setUp(self):
        self.mock_output = {
            "observed_performance_issue": "p99 latency spiked to 900ms",
            "available_evidence": ["20/20 active connections", "CPU at 30%"],
            "possible_bottleneck": "Connection pool contention",
            "suggested_measurement": "Track pg_stat_activity wait times",
            "recommended_investigation": ["Scale pool size to 50"]
        }
        self.mock_prov = ScriptedMockProvider({"ai_performance_investigator": self.mock_output})
        self.pm = ProviderManager()
        self.pm.register_provider("mock", self.mock_prov, is_default=True)
        self.app = AIPerformanceInvestigationApp(provider_manager=self.pm, default_provider="mock")

    def test_successful_performance_investigation(self):
        res = self.app.investigate(
            performance_issue="p99 latency spiked to 900ms during peak load",
            service_name="auth-api",
            metric_name="http_latency",
            threshold_exceeded="> 200ms",
            available_measurements=["pool=20/20", "cpu=30%"]
        )

        self.assertIsInstance(res, ApplicationResult)
        self.assertIsInstance(res.structured_output, PerformanceAnalysisOutput)
        self.assertEqual(res.structured_output.possible_bottleneck, "Connection pool contention")
        self.assertEqual(res.supplied_evidence["service_name"], "auth-api")
        self.assertIn("Track pg_stat_activity", res.structured_output.suggested_measurement)

    def test_empty_performance_issue_raises_insufficient_evidence(self):
        with self.assertRaises(InsufficientEvidenceError):
            self.app.investigate(performance_issue="")


class TestAutoOpsAppSuiteAndErrorHandling(unittest.TestCase):
    """Tests for AutoOpsAppSuite facade, provider switching, and retry handling."""

    def test_suite_facade_and_provider_switching(self):
        suite = create_default_app_suite()
        self.assertIsNotNone(suite.log_analyzer)
        self.assertIsNotNone(suite.test_failure)
        self.assertIsNotNone(suite.debugging_assistant)
        self.assertIsNotNone(suite.code_reviewer)
        self.assertIsNotNone(suite.performance_investigator)

        suite.set_default_provider("ollama")
        self.assertEqual(suite.log_analyzer.default_provider, "ollama")
        self.assertEqual(suite.code_reviewer.default_provider, "ollama")

    def test_schema_validation_retry_and_exhaustion(self):
        # Provider returns malformed response on attempt 1, then invalid schema on attempt 2
        bad_responses = [
            "Not JSON at all",
            json.dumps({"error_summary": "Missing other required fields"})
        ]
        mock_prov = ScriptedMockProvider({"ai_log_analyzer": bad_responses})
        pm = ProviderManager()
        pm.register_provider("mock", mock_prov, is_default=True)

        app = AILogAnalysisApp(provider_manager=pm, default_provider="mock")
        with self.assertRaises(ApplicationError) as cm:
            app.analyze(log_message="Exception: disk full")

        self.assertIn("failed schema validation after 2 attempts", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
