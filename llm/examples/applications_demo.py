"""applications_demo.py - Practical Demonstrations of the 5 AutoOps LLM Applications.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.4)

Demonstrates offline execution of:
1. AILogAnalysisApp (PostgreSQL connection triage).
2. AITestFailureAnalysisApp (Unit test assertion diagnosis).
3. AIDebuggingAssistantApp (Memory leak remediation guidance).
4. AICodeReviewApp (SQL injection & transaction vulnerability review).
5. AIPerformanceInvestigationApp (p99 latency bottleneck investigation).
"""

import sys
import os
import json
from typing import Dict, Any

# Ensure repository root is on sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from llm.applications.suite import AutoOpsAppSuite
from llm.providers.base import BaseLLMProvider, LLMRequest, LLMResponse, UsageInfo
from llm.providers.config import ProviderConfig
from llm.providers.manager import ProviderManager


class DynamicScriptedProvider(BaseLLMProvider):
    """Deterministic offline provider serving realistic structured JSON for each application task."""

    def __init__(self, name: str = "autoops-demo-engine"):
        super().__init__(name=name, config=ProviderConfig(provider="mock", model="autoops-smart-v3"))

    def check_availability(self) -> bool:
        return True

    def generate(self, request: LLMRequest) -> LLMResponse:
        app_name = request.metadata.get("application", "")
        prompt_text = request.get_prompt_text().lower()

        if app_name == "ai_log_analyzer" or "error_summary" in prompt_text:
            payload = {
                "error_summary": "Connection refused to PostgreSQL database on localhost:5432.",
                "observed_evidence": [
                    "psycopg2.OperationalError: could not connect to server: Connection refused",
                    "Target socket localhost:5432 unreachable"
                ],
                "possible_explanations": [
                    "PostgreSQL service daemon is not running on the host",
                    "Database port 5432 blocked by local firewall or container bridge"
                ],
                "confidence": "HIGH",
                "uncertainty_notes": "Container logs required to confirm whether process crashed on startup.",
                "suggested_investigation_steps": [
                    "Run 'pg_isready -h localhost -p 5432' to check database status",
                    "Inspect daemon logs via 'docker logs postgres-container'"
                ]
            }
        elif app_name == "ai_test_failure_analyzer" or "test_name" in prompt_text:
            payload = {
                "test_name": "tests.test_metrics.test_calculate_summary_statistics",
                "failure_summary": "AssertionError: expected avg_duration 45.0, observed 0.0",
                "error_details": "assert result.avg_duration == 45.0 (+- 0.01) [left=0.0, right=45.0]",
                "possible_causes": [
                    "Filter condition 'j.is_completed()' excluded all jobs due to mock status mismatch",
                    "Job list fixture was uncompleted prior to summary calculation"
                ],
                "suggested_debugging_steps": [
                    "Verify Job.status is set to COMPLETED in test fixture",
                    "Add print or breakpoint in calculate_summary to inspect input job list"
                ]
            }
        elif app_name == "ai_debugging_assistant" or "problem_description" in prompt_text:
            payload = {
                "problem_description": "Worker memory usage climbs 50MB per batch until OOM killed after 2 hours.",
                "recommended_action": "Evict processed embedding tensors from global session cache.",
                "reason": "Retained tensor references prevent Python garbage collection across batch loops.",
                "risk_level": "LOW",
                "verification_steps": [
                    "Profile memory allocation using tracemalloc across 50 simulated batches",
                    "Verify memory remains flat below 200MB threshold"
                ]
            }
        elif app_name == "ai_code_reviewer" or "overall_summary" in prompt_text:
            payload = {
                "overall_summary": "Pull request contains a high-risk SQL injection vulnerability in account balance query.",
                "findings": [
                    {
                        "severity": "CRITICAL",
                        "file_or_location": "services/payment.py:4",
                        "explanation": "f-string parameter interpolation allows arbitrary SQL injection in SELECT balance query.",
                        "suggested_improvement": "Use parameterized queries with bind variables: db.execute('SELECT balance FROM accounts WHERE id = ?', (account_id,))"
                    },
                    {
                        "severity": "MAJOR",
                        "file_or_location": "services/payment.py:6",
                        "explanation": "Account balance update executes without database transaction wrapper.",
                        "suggested_improvement": "Enclose payment deduction inside an atomic db.transaction() context manager."
                    }
                ]
            }
        elif app_name == "ai_performance_investigator" or "observed_performance_issue" in prompt_text:
            payload = {
                "observed_performance_issue": "p99 API latency increased from 45ms to 850ms during peak load.",
                "available_evidence": [
                    "Database connection pool waiting threads spiked to 20/20 capacity",
                    "CPU utilization remained below 35% on application tier"
                ],
                "possible_bottleneck": "Database connection pool exhaustion and lock wait contention.",
                "suggested_measurement": "Monitor pg_stat_activity active queries and pool acquisition wait times.",
                "recommended_investigation": [
                    "Increase connection pool max_size from 20 to 50",
                    "Audit slow queries holding transactions open across remote HTTP calls"
                ]
            }
        else:
            payload = {
                "error_summary": "Generic AutoOps engineering analysis completed.",
                "observed_evidence": ["Standard telemetry received"],
                "possible_explanations": ["Operational inspection completed"],
                "confidence": "MEDIUM",
                "suggested_investigation_steps": ["Review system health metrics"]
            }

        return LLMResponse(
            text=json.dumps(payload, indent=2),
            provider=self.name,
            model=self.config.model,
            usage=UsageInfo(input_tokens=180, output_tokens=110, total_tokens=290),
            finish_reason="stop",
            latency_seconds=0.018,
            metadata={"simulated": True}
        )


def run_all_applications_demo():
    """Runs all 5 Phase 6.4 applications using the unified suite and offline provider."""
    print("=" * 80)
    print("AutoOps AI - Phase 6.4 Practical LLM Applications Layer [Offline Verification]")
    print("=" * 80)

    # 1. Initialize Suite with Mock Provider
    mock_prov = DynamicScriptedProvider()
    pm = ProviderManager()
    pm.register_provider("mock", mock_prov, is_default=True)
    suite = AutoOpsAppSuite(provider_manager=pm, default_provider="mock")

    # 2. Run App 1: Log Analysis
    print("\n[Application 1: AI-Powered Log Analysis]")
    r1 = suite.log_analyzer.analyze(
        log_message="psycopg2.OperationalError: could not connect to server: Connection refused (0x0000274D/10061)",
        service_name="payment-processor",
        environment="staging",
        severity="CRITICAL",
        stack_trace='File "services/db.py", line 42, in connect\n  conn = psycopg2.connect(host="localhost", port=5432)'
    )
    print(f"Main Error: {r1.structured_output.error_summary}")
    print(f"Confidence: {r1.structured_output.confidence}")
    print(f"Evidence Facts: {r1.structured_output.observed_evidence}")
    print(f"Investigation Steps: {r1.structured_output.suggested_investigation_steps}")

    # 3. Run App 2: Test Failure Analysis
    print("\n[Application 2: Test Failure Analysis]")
    r2 = suite.test_failure.analyze(
        test_name="tests.test_metrics.test_calculate_summary_statistics",
        test_file="tests/test_metrics.py",
        failure_message="AssertionError: assert 0.0 == 45.0 (+- 0.01)",
        assertion_details="assert result.avg_duration == 45.0 (left=0.0, right=45.0)"
    )
    print(f"Test: {r2.structured_output.test_name}")
    print(f"Category: {r2.metadata['failure_category']}")
    print(f"Likely Causes: {r2.structured_output.possible_causes}")
    print(f"Debugging Steps: {r2.structured_output.suggested_debugging_steps}")

    # 4. Run App 3: AI Debugging Assistant
    print("\n[Application 3: AI Debugging Assistant]")
    r3 = suite.debugging_assistant.advise(
        error_description="Memory leak in batch embedding pipeline",
        observed_symptoms="Worker memory grows 50MB per batch until OOM kill",
        affected_components="embedding_cache, batch_worker",
        reproduction_steps="Run 100 iterations of embedding generation"
    )
    print(f"Action: {r3.structured_output.recommended_action}")
    print(f"Risk Level: {r3.structured_output.risk_level}")
    print(f"Verification: {r3.structured_output.verification_steps}")

    # 5. Run App 4: AI Code Review
    print("\n[Application 4: AI Code Review Assistant]")
    r4 = suite.code_reviewer.review(
        code_diff=(
            "--- a/services/payment.py\n"
            "+++ b/services/payment.py\n"
            " def process_payment(account_id, amount):\n"
            "+    query = f'SELECT balance FROM accounts WHERE id = {account_id}'\n"
            "+    db.execute(query)\n"
        ),
        file_path="services/payment.py",
        language="python",
        change_description="Refactoring database calls to f-strings"
    )
    print(f"Summary: {r4.structured_output.overall_summary}")
    print(f"Findings Count: {len(r4.structured_output.findings)}")
    for f in r4.structured_output.findings:
        print(f"  [{f.severity}] {f.file_or_location}: {f.explanation}")

    # 6. Run App 5: Performance Investigation
    print("\n[Application 5: Performance Issue Investigation]")
    r5 = suite.performance_investigator.investigate(
        performance_issue="p99 API latency spiked to 850ms",
        service_name="api-gateway",
        metric_name="http_request_duration_seconds",
        threshold_exceeded="> 200ms threshold for 15 minutes",
        duration_of_spike="15 minutes",
        available_measurements=["pool_active=20/20", "cpu_utilization=32%"]
    )
    print(f"Bottleneck: {r5.structured_output.possible_bottleneck}")
    print(f"Suggested Metric: {r5.structured_output.suggested_measurement}")
    print(f"Investigation Steps: {r5.structured_output.recommended_investigation}")

    print("\n" + "=" * 80)
    print("All 5 AutoOps LLM Applications completed successfully.")
    print("=" * 80)


if __name__ == "__main__":
    run_all_applications_demo()
