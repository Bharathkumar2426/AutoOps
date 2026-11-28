"""log_analyzer_app.py - AI-Powered Log Analysis Application.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.4)

Provides:
- AILogAnalysisApp: High-level log triage application explaining errors in beginner-friendly
  technical language, identifying plausible operational causes, and formulating non-destructive
  investigative steps without hallucinating missing log evidence.
"""

from typing import Dict, Any, Optional, List
import time

from .base_app import BaseAutoOpsApp, ApplicationResult, InsufficientEvidenceError
from ..structured.schemas import ErrorAnalysisOutput
from ..prompting.autoops_prompts import ERROR_LOG_TEMPLATE
from ..fundamentals.generation_config import GenerationConfig


class AILogAnalysisApp(BaseAutoOpsApp):
    """
    AI-Powered Log Analysis Application.
    Triage operational incidents by explaining root causes, extracting evidence, and
    recommending safe diagnostic commands.
    """

    @property
    def application_name(self) -> str:
        return "ai_log_analyzer"

    def analyze(
        self,
        log_message: str,
        service_name: str = "AutoOps-Service",
        environment: str = "production",
        severity: str = "ERROR",
        stack_trace: Optional[str] = None,
        log_context: Optional[str] = None,
        existing_analysis: Optional[Dict[str, Any]] = None,
        provider_name: Optional[str] = None,
        generation_config: Optional[GenerationConfig] = None,
        fallback_providers: Optional[List[str]] = None
    ) -> ApplicationResult[ErrorAnalysisOutput]:
        """
        Analyzes a log message or stack trace.

        Raises:
            InsufficientEvidenceError: If log_message is empty or whitespace.
        """
        if not log_message or not log_message.strip():
            raise InsufficientEvidenceError(
                "Cannot perform AI log analysis: 'log_message' is empty or missing.",
                missing_inputs=["log_message"]
            )

        start_time = time.perf_counter()

        # Build prompt using ERROR_LOG_TEMPLATE
        effective_stack = stack_trace.strip() if stack_trace and stack_trace.strip() else "No stack trace provided."
        if log_context and log_context.strip():
            effective_stack = f"{effective_stack}\n\nAdditional Log Context:\n{log_context.strip()}"
        if existing_analysis:
            effective_stack = f"{effective_stack}\n\nPre-Existing Telemetry / Heuristic Analysis:\n{existing_analysis}"

        prompt_str = ERROR_LOG_TEMPLATE.render(
            service_name=service_name,
            environment=environment,
            severity=severity,
            log_message=log_message.strip(),
            stack_trace=effective_stack
        )

        # Execute structured LLM request with ErrorAnalysisOutput schema
        structured_output, llm_resp = self._execute_prompt_with_schema(
            prompt_text=prompt_str,
            schema_class=ErrorAnalysisOutput,
            provider_name=provider_name,
            generation_config=generation_config,
            fallback_providers=fallback_providers
        )

        latency = time.perf_counter() - start_time

        # Preserve supplied evidence
        supplied_evidence = {
            "log_message": log_message.strip(),
            "service_name": service_name,
            "environment": environment,
            "severity": severity,
            "has_stack_trace": bool(stack_trace and stack_trace.strip()),
            "has_log_context": bool(log_context and log_context.strip()),
            "has_existing_analysis": existing_analysis is not None,
        }

        return ApplicationResult(
            application_name=self.application_name,
            structured_output=structured_output,
            raw_text=llm_resp.text,
            supplied_evidence=supplied_evidence,
            uncertainty_notes=structured_output.uncertainty_notes,
            provider_used=llm_resp.provider,
            model_used=llm_resp.model,
            latency_seconds=latency,
            usage=llm_resp.usage,
            metadata={
                "confidence": structured_output.confidence,
                "suggested_steps_count": len(structured_output.suggested_investigation_steps)
            }
        )
