"""log_investigation.py - Intelligent Log Investigation RAG Workflow.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphases 7.4 & 7.5)

Provides:
- LogInvestigationWorkflow: Specialized engineering workflow for investigating
  runtime logs, exceptions, and stack traces against historical logs and runbooks,
  parsing log levels and producing structured EngineeringInvestigationReports.
"""

from typing import Dict, Any, Optional, List
import os
import re

from rag.workflows.base import BaseRAGWorkflow
from rag.pipeline.models import RAGResponse
from rag.retrieval.models import RetrievalStrategy
from rag.reports import EngineeringInvestigationReport

# Optional reuse of Phase 1 log parser
try:
    from log_analyzer import parse_log_line
except ImportError:
    parse_log_line = None


class LogInvestigationWorkflow(BaseRAGWorkflow):
    """
    Workflow for diagnosing software and system log errors.
    
    Extracts relevant logs and runbook guidance, isolates facts vs hypotheses,
    and returns evidence-backed diagnostic actions.
    """

    def investigate(
        self,
        error_log: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
        rerank: bool = True,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> RAGResponse:
        """
        Investigates an error log snippet or query, returning a RAGResponse.
        """
        # If error_log is a path to an existing log file, read its content
        log_content = self._resolve_log_input(error_log)

        return self._execute(
            query=log_content,
            task_type="log_investigation",
            strategy=RetrievalStrategy.HYBRID,
            top_k=top_k,
            filters=filters,
            min_score=min_score,
            rerank=rerank,
            provider=provider,
            model=model,
        )

    def run_investigation(
        self,
        log_input: str,
        question: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
        rerank: bool = True,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> EngineeringInvestigationReport:
        """
        Full engineering investigation returning a standardized EngineeringInvestigationReport.
        """
        log_text = self._resolve_log_input(log_input)
        
        # Parse log lines to extract structured diagnostic facts if applicable
        parsed_stats = self._analyze_log_lines(log_text)

        search_query = log_text
        if question:
            search_query = f"{question}\n\nLog Content:\n{log_text}"

        rag_resp = self.investigate(
            error_log=search_query,
            top_k=top_k,
            filters=filters,
            min_score=min_score,
            rerank=rerank,
            provider=provider,
            model=model,
        )

        # Merge parsed facts with RAG facts
        for stat in parsed_stats:
            if stat not in rag_resp.facts:
                rag_resp.facts.insert(0, stat)

        title = "Intelligent Log & Error Investigation Report"
        query_desc = question or (log_input[:80] + "..." if len(log_input) > 80 else log_input)

        return self._build_investigation_report(
            title=title,
            question=query_desc,
            rag_response=rag_resp,
            verification_plan=[
                "Verify service configuration and network sockets mentioned in log traces.",
                "Review log rotation and downstream dependency health.",
                "Re-run failed scenario with debug logging enabled.",
            ],
        )

    def _resolve_log_input(self, log_input: str) -> str:
        """If log_input is an existing file path, loads its content; otherwise returns input string."""
        if isinstance(log_input, str) and len(log_input) < 1000 and os.path.exists(log_input) and os.path.isfile(log_input):
            try:
                with open(log_input, "r", encoding="utf-8", errors="replace") as f:
                    return f.read()
            except Exception:
                pass
        return log_input

    def _analyze_log_lines(self, text: str) -> List[str]:
        """Extracts parsed line counts and error summaries using log_analyzer if available."""
        facts: List[str] = []
        lines = text.splitlines()
        error_lines = 0
        warning_lines = 0

        for line in lines:
            line_str = line.strip()
            if not line_str:
                continue

            parsed = parse_log_line(line_str) if parse_log_line else None
            if parsed:
                lvl = parsed.get("level", "").upper()
                if lvl in ("ERROR", "FATAL", "CRITICAL"):
                    error_lines += 1
                elif lvl in ("WARN", "WARNING"):
                    warning_lines += 1
            else:
                if re.search(r"\[(ERROR|FATAL|CRITICAL)\]", line_str, re.IGNORECASE) or "Error:" in line_str:
                    error_lines += 1

        if error_lines > 0:
            facts.append(f"Detected {error_lines} error events in analyzed log stream.")
        if warning_lines > 0:
            facts.append(f"Detected {warning_lines} warning events in analyzed log stream.")

        return facts
