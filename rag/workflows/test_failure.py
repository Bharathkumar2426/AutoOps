"""test_failure.py - Intelligent Test Failure Investigation RAG Workflow.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphases 7.4 & 7.5)

Provides:
- TestFailureInvestigationWorkflow: Specialized engineering workflow for triaging
  test failures, correlating test assertions with source implementations, and
  producing standardized EngineeringInvestigationReports.
"""

from typing import Dict, Any, Optional, List
import os
import re

from rag.workflows.base import BaseRAGWorkflow
from rag.pipeline.models import RAGResponse
from rag.retrieval.models import RetrievalStrategy
from rag.reports import EngineeringInvestigationReport


class TestFailureInvestigationWorkflow(BaseRAGWorkflow):
    """
    Workflow for diagnosing test suite failures and regression breaks.
    
    Correlates failure messages with source code and test logs, identifying
    environment vs dependency vs application causes with verification steps.
    """
    __test__ = False  # Prevent pytest from treating this workflow class as a test suite

    def investigate_failure(
        self,
        failure_details: str,
        test_name: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
        rerank: bool = True,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> RAGResponse:
        """
        Diagnoses a test failure, returning a RAGResponse.
        """
        raw_text = self._resolve_input(failure_details)
        query_str = raw_text
        if test_name:
            query_str = f"Test: {test_name}\nFailure: {raw_text}"

        return self._execute(
            query=query_str,
            task_type="test_failure",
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
        failure_input: str,
        test_name: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
        rerank: bool = True,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> EngineeringInvestigationReport:
        """
        Executes complete test failure investigation returning an EngineeringInvestigationReport.
        """
        raw_text = self._resolve_input(failure_input)

        # Parse test failure markers
        parsed_facts = self._extract_failure_facts(raw_text, test_name)

        rag_resp = self.investigate_failure(
            failure_details=raw_text,
            test_name=test_name,
            top_k=top_k,
            filters=filters,
            min_score=min_score,
            rerank=rerank,
            provider=provider,
            model=model,
        )

        for pf in parsed_facts:
            if pf not in rag_resp.facts:
                rag_resp.facts.insert(0, pf)

        title = f"Test Failure Investigation: {test_name or 'Pytest / CI Failure'}"

        return self._build_investigation_report(
            title=title,
            question=f"Test failure in '{test_name or 'unspecified test'}'",
            rag_response=rag_resp,
            verification_plan=[
                f"Run target test in isolation: pytest {test_name or ''} -v",
                "Review test setup fixtures and mocked external dependencies.",
                "Verify application logic assertions against retrieved source code.",
            ],
        )

    def _resolve_input(self, failure_input: str) -> str:
        """If failure_input is an existing file path, loads its content."""
        if isinstance(failure_input, str) and len(failure_input) < 1000 and os.path.exists(failure_input) and os.path.isfile(failure_input):
            try:
                with open(failure_input, "r", encoding="utf-8", errors="replace") as f:
                    return f.read()
            except Exception:
                pass
        return failure_input

    def _extract_failure_facts(self, text: str, test_name: Optional[str]) -> List[str]:
        """Extracts failure details from pytest or exception outputs."""
        facts: List[str] = []
        if test_name:
            facts.append(f"Failing test identified: '{test_name}'")

        # Check for pytest failure markers
        failed_match = re.search(r"FAILED\s+([^\s]+)", text)
        if failed_match and not test_name:
            facts.append(f"Identified failing test from report: '{failed_match.group(1)}'")

        exc_match = re.search(r"([A-Za-z0-9_]+Error|Exception):\s*(.*)", text)
        if exc_match:
            facts.append(f"Observed Exception: {exc_match.group(1)} - {exc_match.group(2).strip()}")

        return facts
