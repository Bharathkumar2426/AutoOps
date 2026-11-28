"""debugging_assistant_app.py - AI Debugging Assistant Application.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.4)

Provides:
- AIDebuggingAssistantApp: Suggests actionable fixes, diagnostic hypotheses, and safe verification
  steps for complex runtime defects without performing automated or destructive code modifications.
"""

from typing import Dict, Any, Optional, List
import time

from .base_app import BaseAutoOpsApp, ApplicationResult, InsufficientEvidenceError
from ..structured.schemas import DebuggingRecommendationsOutput
from ..prompting.autoops_prompts import DEBUGGING_SUGGESTION_TEMPLATE
from ..fundamentals.generation_config import GenerationConfig


class AIDebuggingAssistantApp(BaseAutoOpsApp):
    """
    AI Debugging Assistant Application.
    Provides hypothesis-driven debugging guidance, identifying risks and non-disruptive steps.
    """

    @property
    def application_name(self) -> str:
        return "ai_debugging_assistant"

    def advise(
        self,
        error_description: str,
        traceback: Optional[str] = None,
        relevant_logs: Optional[str] = None,
        source_code_context: Optional[str] = None,
        observed_symptoms: Optional[str] = None,
        affected_components: Optional[str] = None,
        reproduction_steps: Optional[str] = None,
        provider_name: Optional[str] = None,
        generation_config: Optional[GenerationConfig] = None,
        fallback_providers: Optional[List[str]] = None
    ) -> ApplicationResult[DebuggingRecommendationsOutput]:
        """
        Generates actionable debugging recommendations.

        Raises:
            InsufficientEvidenceError: If error_description is empty.
        """
        if not error_description or not error_description.strip():
            raise InsufficientEvidenceError(
                "Cannot provide debugging advice: 'error_description' is empty or missing.",
                missing_inputs=["error_description"]
            )

        start_time = time.perf_counter()

        # Build symptoms and context
        symptoms = observed_symptoms.strip() if observed_symptoms and observed_symptoms.strip() else error_description.strip()
        if traceback and traceback.strip():
            symptoms = f"{symptoms}\n\nTraceback:\n{traceback.strip()}"
        if relevant_logs and relevant_logs.strip():
            symptoms = f"{symptoms}\n\nRelevant Log Excerpts:\n{relevant_logs.strip()}"
        if source_code_context and source_code_context.strip():
            symptoms = f"{symptoms}\n\nSource Code Context:\n```\n{source_code_context.strip()}\n```"

        repro = reproduction_steps.strip() if reproduction_steps and reproduction_steps.strip() else "No explicit automated reproduction steps provided."
        components = affected_components.strip() if affected_components and affected_components.strip() else "Unspecified component"

        prompt_str = DEBUGGING_SUGGESTION_TEMPLATE.render(
            incident_summary=error_description.strip(),
            observed_symptoms=symptoms,
            affected_components=components,
            reproduction_steps=repro
        )

        structured_output, llm_resp = self._execute_prompt_with_schema(
            prompt_text=prompt_str,
            schema_class=DebuggingRecommendationsOutput,
            provider_name=provider_name,
            generation_config=generation_config,
            fallback_providers=fallback_providers
        )

        latency = time.perf_counter() - start_time

        supplied_evidence = {
            "error_description": error_description.strip(),
            "has_traceback": bool(traceback and traceback.strip()),
            "has_logs": bool(relevant_logs and relevant_logs.strip()),
            "has_source_code": bool(source_code_context and source_code_context.strip()),
            "has_reproduction_steps": bool(reproduction_steps and reproduction_steps.strip()),
        }

        uncertainty = None
        if not source_code_context or not source_code_context.strip():
            uncertainty = "Source code context was not provided; recommendations are based on runtime symptoms and tracebacks."

        return ApplicationResult(
            application_name=self.application_name,
            structured_output=structured_output,
            raw_text=llm_resp.text,
            supplied_evidence=supplied_evidence,
            uncertainty_notes=uncertainty,
            provider_used=llm_resp.provider,
            model_used=llm_resp.model,
            latency_seconds=latency,
            usage=llm_resp.usage,
            metadata={
                "risk_level": structured_output.risk_level,
                "verification_steps_count": len(structured_output.verification_steps),
                "automated_modification": False
            }
        )
