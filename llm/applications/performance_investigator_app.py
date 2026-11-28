"""performance_investigator_app.py - AI Performance Investigation Application.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.4)

Provides:
- AIPerformanceInvestigationApp: Diagnoses latency spikes, throughput bottlenecks, and resource
  exhaustion, categorizing potential root causes into CPU, memory/GC, I/O wait, or database contention.
  Never fabricates metrics, profiling timings, or telemetry measurements.
"""

from typing import Dict, Any, Optional, List
import time

from .base_app import BaseAutoOpsApp, ApplicationResult, InsufficientEvidenceError
from ..structured.schemas import PerformanceAnalysisOutput
from ..prompting.autoops_prompts import PERFORMANCE_INVESTIGATION_TEMPLATE
from ..fundamentals.generation_config import GenerationConfig


class AIPerformanceInvestigationApp(BaseAutoOpsApp):
    """
    AI Performance Issue Investigation Application.
    Correlates metric anomalies with deployment events and recommends non-invasive profiling plans.
    """

    @property
    def application_name(self) -> str:
        return "ai_performance_investigator"

    def investigate(
        self,
        performance_issue: str,
        service_name: str = "AutoOps-Service",
        metric_name: Optional[str] = None,
        threshold_exceeded: Optional[str] = None,
        duration_of_spike: Optional[str] = None,
        telemetry_data: Optional[Dict[str, Any]] = None,
        available_measurements: Optional[List[str]] = None,
        recent_deployments: Optional[str] = None,
        provider_name: Optional[str] = None,
        generation_config: Optional[GenerationConfig] = None,
        fallback_providers: Optional[List[str]] = None
    ) -> ApplicationResult[PerformanceAnalysisOutput]:
        """
        Investigates a performance anomaly or bottleneck.

        Raises:
            InsufficientEvidenceError: If performance_issue is empty.
        """
        if not performance_issue or not performance_issue.strip():
            raise InsufficientEvidenceError(
                "Cannot investigate performance: 'performance_issue' description is empty or missing.",
                missing_inputs=["performance_issue"]
            )

        start_time = time.perf_counter()

        m_name = metric_name.strip() if metric_name and metric_name.strip() else "Latency / Throughput"
        t_exceeded = threshold_exceeded.strip() if threshold_exceeded and threshold_exceeded.strip() else performance_issue.strip()
        d_spike = duration_of_spike.strip() if duration_of_spike and duration_of_spike.strip() else "Unknown duration"

        deployments = recent_deployments.strip() if recent_deployments and recent_deployments.strip() else "No recent deployments logged prior to the incident."
        if telemetry_data:
            deployments = f"{deployments}\n\nObserved Telemetry Metrics:\n{telemetry_data}"
        if available_measurements:
            meas_str = "\n".join(f"- {m}" for m in available_measurements)
            deployments = f"{deployments}\n\nAvailable Telemetry Measurements:\n{meas_str}"

        prompt_str = PERFORMANCE_INVESTIGATION_TEMPLATE.render(
            service_name=service_name.strip(),
            metric_name=m_name,
            threshold_exceeded=t_exceeded,
            duration_of_spike=d_spike,
            recent_deployments=deployments
        )

        structured_output, llm_resp = self._execute_prompt_with_schema(
            prompt_text=prompt_str,
            schema_class=PerformanceAnalysisOutput,
            provider_name=provider_name,
            generation_config=generation_config,
            fallback_providers=fallback_providers
        )

        latency = time.perf_counter() - start_time

        supplied_evidence = {
            "performance_issue": performance_issue.strip(),
            "service_name": service_name.strip(),
            "metric_name": m_name,
            "threshold_exceeded": t_exceeded,
            "duration_of_spike": d_spike,
            "has_telemetry_data": telemetry_data is not None,
            "measurements_supplied": available_measurements or [],
            "has_deployments_logged": bool(recent_deployments and recent_deployments.strip()),
        }

        return ApplicationResult(
            application_name=self.application_name,
            structured_output=structured_output,
            raw_text=llm_resp.text,
            supplied_evidence=supplied_evidence,
            uncertainty_notes="Measurements must be verified against APM dashboards before allocating capacity or tuning JVM/OS params.",
            provider_used=llm_resp.provider,
            model_used=llm_resp.model,
            latency_seconds=latency,
            usage=llm_resp.usage,
            metadata={
                "suspected_bottleneck": structured_output.possible_bottleneck,
                "evidence_count": len(structured_output.available_evidence),
                "investigation_steps_count": len(structured_output.recommended_investigation)
            }
        )
