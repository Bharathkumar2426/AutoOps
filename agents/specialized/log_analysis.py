"""log_analysis.py - Specialized Log Analysis Agent.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.3)

Provides:
- LogAnalysisAgent: Specialized engineering agent parsing system execution logs,
  identifying anomalous message patterns, extracting timestamps and error levels,
  and establishing chronological event timelines.
"""

from typing import Optional, Dict, Any, List
import re
import json

from llm.providers.manager import ProviderManager
from ..core.identity import AgentIdentity, AgentConfig, AgentRole
from ..collaboration.context import SubTask
from ..tools.registry import AgentToolRegistry
from .base import SpecializedAgent


class LogAnalysisAgent(SpecializedAgent):
    """
    Specialized agent analyzing execution logs and operational traces.
    
    Responsibilities:
    - Inspects system runtime logs and service execution traces.
    - Counts and categorizes error/warning log levels.
    - Extracts anomalous sequences, timeout cascades, and network dropouts.
    - Formulates structured log timeline findings.
    """

    def __init__(
        self,
        identity: Optional[AgentIdentity] = None,
        config: Optional[AgentConfig] = None,
        provider_manager: Optional[ProviderManager] = None,
        tool_registry: Optional[AgentToolRegistry] = None,
    ) -> None:
        agent_identity = identity or AgentIdentity(
            name="LogAnalysisAgent",
            role=AgentRole.LOG_INVESTIGATOR,
            description="Specialized agent analyzing runtime logs, correlating error events, and detecting anomalies.",
            capabilities=[
                "log_stream_parsing",
                "error_level_categorization",
                "anomaly_detection",
                "timeline_reconstruction",
            ],
        )
        super().__init__(
            identity=agent_identity,
            config=config,
            provider_manager=provider_manager,
            tool_registry=tool_registry,
        )

    def _process_subtask(
        self,
        subtask: SubTask,
        scoped_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Analyzes logs from scoped evidence."""
        evidence = scoped_context.get("relevant_evidence", {})

        # Extract log text from evidence
        raw_logs = ""
        for k in ("execution_logs", "logs", "service_logs", "traceback", "system_output"):
            if k in evidence:
                val = evidence[k]
                raw_logs = val if isinstance(val, str) else json.dumps(val, indent=2)
                break

        if not raw_logs:
            raw_logs = subtask.description

        # Query LLM for deep reasoning
        system_inst = (
            "You are the AutoOps Log Analysis Agent. Your role is to examine execution logs, "
            "identify error spikes, extract anomalies, and construct chronological event sequences. "
            "Respond ONLY with a valid JSON object matching the requested schema."
        )
        prompt = (
            f"ANALYZE SYSTEM LOGS SUBTASK:\n"
            f"Subtask Title: {subtask.title}\n"
            f"Description: {subtask.description}\n\n"
            f"LOG EVIDENCE:\n{raw_logs[:3000]}\n\n"
            "Return JSON with schema:\n"
            "{\n"
            '  "total_log_entries": <integer>,\n'
            '  "error_count": <integer>,\n'
            '  "warning_count": <integer>,\n'
            '  "detected_anomalies": ["<anomaly_description>"],\n'
            '  "chronological_events": ["<event_time_and_description>"],\n'
            '  "primary_log_signature": "<primary_error_signature>",\n'
            '  "log_analysis_summary": "<summary_of_log_findings>"\n'
            "}"
        )

        llm_findings = self._query_llm(prompt=prompt, system_instruction=system_inst)
        if llm_findings and isinstance(llm_findings, dict) and "primary_log_signature" in llm_findings:
            return llm_findings

        # Deterministic extraction fallback
        return self._extract_deterministic_findings(raw_logs)

    def _extract_deterministic_findings(self, raw_logs: str) -> Dict[str, Any]:
        """Extracts structured log findings deterministically."""
        lines = [line.strip() for line in raw_logs.splitlines() if line.strip()]
        error_count = sum(1 for line in lines if "ERROR" in line.upper() or "EXCEPTION" in line.upper())
        warning_count = sum(1 for line in lines if "WARNING" in line.upper() or "WARN" in line.upper())

        anomalies = []
        events = []
        primary_signature = "Unknown log event"

        for line in lines:
            if "ERROR" in line.upper() or "CRITICAL" in line.upper() or "EXCEPTION" in line.upper():
                anomalies.append(line[:120])
                if primary_signature == "Unknown log event":
                    primary_signature = line[:120]
            if re.search(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}:\d{2}", line):
                events.append(line[:100])

        if not anomalies and lines:
            anomalies.append(lines[0][:120])
            primary_signature = lines[0][:120]

        return {
            "total_log_entries": len(lines),
            "error_count": max(error_count, 1 if anomalies else 0),
            "warning_count": warning_count,
            "detected_anomalies": anomalies[:5],
            "chronological_events": events[:5],
            "primary_log_signature": primary_signature,
            "log_analysis_summary": (
                f"Parsed {len(lines)} log lines; detected {max(error_count, 1)} error events. "
                f"Primary signature: {primary_signature}"
            ),
        }
