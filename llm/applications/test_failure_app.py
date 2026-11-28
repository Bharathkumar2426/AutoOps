"""test_failure_app.py - AI Test Failure Analysis Application.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.4)

Provides:
- AITestFailureAnalysisApp: Diagnoses unit and regression test failures, correlates failing
  assertions with code diffs, categorizes failure type (application, test logic, environment,
  or dependency issue), and recommends targeted debugging actions.
"""

from typing import Dict, Any, Optional, List
import time

from .base_app import BaseAutoOpsApp, ApplicationResult, InsufficientEvidenceError
from ..structured.schemas import TestFailureAnalysisOutput
from ..prompting.autoops_prompts import TEST_FAILURE_TEMPLATE
from ..fundamentals.generation_config import GenerationConfig


class AITestFailureAnalysisApp(BaseAutoOpsApp):
    """
    AI Test Failure Analysis Application.
    Isolates failing assertions, correlates with code changes, and suggests safe repairs.
    """

    @property
    def application_name(self) -> str:
        return "ai_test_failure_analyzer"

    def _infer_failure_category(self, failure_msg: str, stack_trace: Optional[str]) -> str:
        """Heuristically infers probable failure category based on observed telemetry."""
        combined = f"{failure_msg} {stack_trace or ''}".lower()
        if any(term in combined for term in ["connection refused", "econnrefused", "timeout", "network", "port"]):
            return "environment_issue"
        elif any(term in combined for term in ["modulenotfounderror", "importerror", "pkg_resources", "version"]):
            return "dependency_issue"
        elif any(term in combined for term in ["fixture", "mock", "assert_called", "stale"]):
            return "test_failure"
        else:
            return "application_failure"

    def analyze(
        self,
        test_name: str,
        failure_message: str,
        test_file: str = "unknown_test_file.py",
        assertion_details: Optional[str] = None,
        recent_code_diff: Optional[str] = None,
        stack_trace: Optional[str] = None,
        test_context: Optional[str] = None,
        provider_name: Optional[str] = None,
        generation_config: Optional[GenerationConfig] = None,
        fallback_providers: Optional[List[str]] = None
    ) -> ApplicationResult[TestFailureAnalysisOutput]:
        """
        Diagnoses a test failure.

        Raises:
            InsufficientEvidenceError: If test_name or failure_message is empty.
        """
        missing = []
        if not test_name or not test_name.strip():
            missing.append("test_name")
        if not failure_message or not failure_message.strip():
            missing.append("failure_message")

        if missing:
            raise InsufficientEvidenceError(
                f"Cannot analyze test failure: Missing required evidence inputs: {missing}",
                missing_inputs=missing
            )

        start_time = time.perf_counter()

        # Build prompt using TEST_FAILURE_TEMPLATE
        effective_assertion = assertion_details.strip() if assertion_details and assertion_details.strip() else failure_message.strip()
        if stack_trace and stack_trace.strip():
            effective_assertion = f"{effective_assertion}\n\nTraceback Snippet:\n{stack_trace.strip()}"
        if test_context and test_context.strip():
            effective_assertion = f"{effective_assertion}\n\nTest Harness Context:\n{test_context.strip()}"

        effective_diff = recent_code_diff.strip() if recent_code_diff and recent_code_diff.strip() else "No recent code diff provided."

        prompt_str = TEST_FAILURE_TEMPLATE.render(
            test_name=test_name.strip(),
            test_file=test_file.strip(),
            failure_message=failure_message.strip(),
            assertion_details=effective_assertion,
            recent_code_diff=effective_diff
        )

        structured_output, llm_resp = self._execute_prompt_with_schema(
            prompt_text=prompt_str,
            schema_class=TestFailureAnalysisOutput,
            provider_name=provider_name,
            generation_config=generation_config,
            fallback_providers=fallback_providers
        )

        latency = time.perf_counter() - start_time
        category = self._infer_failure_category(failure_message, stack_trace)

        supplied_evidence = {
            "test_name": test_name.strip(),
            "test_file": test_file.strip(),
            "failure_message": failure_message.strip(),
            "has_assertion_details": bool(assertion_details and assertion_details.strip()),
            "has_diff": bool(recent_code_diff and recent_code_diff.strip()),
            "has_stack_trace": bool(stack_trace and stack_trace.strip()),
            "inferred_category": category,
        }

        return ApplicationResult(
            application_name=self.application_name,
            structured_output=structured_output,
            raw_text=llm_resp.text,
            supplied_evidence=supplied_evidence,
            uncertainty_notes="Inferred category is evidence-based and must be confirmed against test harness logs.",
            provider_used=llm_resp.provider,
            model_used=llm_resp.model,
            latency_seconds=latency,
            usage=llm_resp.usage,
            metadata={
                "failure_category": category,
                "possible_causes_count": len(structured_output.possible_causes),
                "steps_count": len(structured_output.suggested_debugging_steps)
            }
        )
