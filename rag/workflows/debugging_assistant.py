"""debugging_assistant.py - Knowledge-Grounded Debugging Assistant Workflow.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphase 7.5)

Provides:
- DebuggingAssistantWorkflow: Comprehensive debugging assistant combining developer
  problem descriptions, logs, source code, and runbooks to diagnose bugs, isolate
  evidence, propose hypotheses, suggest code areas to inspect, and formulate verification plans.
"""

from typing import Dict, Any, Optional, List

from rag.workflows.base import BaseRAGWorkflow
from rag.pipeline.models import RAGResponse
from rag.retrieval.models import RetrievalStrategy
from rag.reports import EngineeringInvestigationReport


class DebuggingAssistantWorkflow(BaseRAGWorkflow):
    """
    Knowledge-grounded debugging assistant workflow.
    
    Synthesizes project code, documentation, test files, and runtime logs to produce
    comprehensive, evidence-grounded debugging guidance without modifying code automatically.
    """

    def debug_problem(
        self,
        problem_description: str,
        relevant_context: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
        rerank: bool = True,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> RAGResponse:
        """
        Executes debugging inquiry, returning a RAGResponse.
        """
        query_text = problem_description
        if relevant_context:
            query_text = f"Problem Description: {problem_description}\nContext Snippet:\n{relevant_context}"

        return self._execute(
            query=query_text,
            task_type="general",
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
        problem_description: str,
        relevant_context: Optional[str] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
        rerank: bool = True,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> EngineeringInvestigationReport:
        """
        Runs complete debugging analysis returning an audit-ready EngineeringInvestigationReport.
        """
        rag_resp = self.debug_problem(
            problem_description=problem_description,
            relevant_context=relevant_context,
            top_k=top_k,
            filters=filters,
            min_score=min_score,
            rerank=rerank,
            provider=provider,
            model=model,
        )

        title = f"Debugging Investigation: {problem_description[:50]}..."

        # Ensure at least one hypothesis exists if evidence was found
        if not rag_resp.hypotheses and rag_resp.sources:
            rag_resp.hypotheses.append(f"Potential root cause related to implementation in `{rag_resp.sources[0]}`.")

        # Formulate debugging verification plan
        verification_plan = [
            "Reproduce reported problem locally with minimal test case.",
            "Inspect cited code locations and compare against expected behavior.",
            "Run unit and integration tests covering the affected module.",
            "Verify environment configurations and dependency services.",
        ]

        suggested_fixes = []
        if rag_resp.hypotheses:
            suggested_fixes.append(f"Investigate hypothesis: {rag_resp.hypotheses[0]}")
        if rag_resp.sources:
            suggested_fixes.append(f"Review implementation logic in `{rag_resp.sources[0]}`.")

        return self._build_investigation_report(
            title=title,
            question=problem_description,
            rag_response=rag_resp,
            suggested_fixes=suggested_fixes,
            verification_plan=verification_plan,
        )
