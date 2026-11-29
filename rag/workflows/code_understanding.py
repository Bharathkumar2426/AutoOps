"""code_understanding.py - Source Code Understanding RAG Workflow.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphases 7.4 & 7.5)

Provides:
- CodeUnderstandingWorkflow: Specialized engineering workflow for answering questions
  about project architecture, implementation logic, classes, and workflows,
  returning standardized EngineeringInvestigationReports.
"""

from typing import Dict, Any, Optional

from rag.workflows.base import BaseRAGWorkflow
from rag.pipeline.models import RAGResponse
from rag.retrieval.models import RetrievalStrategy
from rag.reports import EngineeringInvestigationReport


class CodeUnderstandingWorkflow(BaseRAGWorkflow):
    """
    Workflow for codebase comprehension and architectural inquiry.
    
    Retrieves relevant source code files and architecture documentation, cites
    exact source paths, and acknowledges missing context.
    """

    def explain(
        self,
        question: str,
        top_k: int = 5,
        file_type: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
        rerank: bool = True,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> RAGResponse:
        """
        Explains code implementation or project architecture, returning a RAGResponse.
        """
        active_filters = dict(filters) if filters else {}
        if file_type and "file_type" not in active_filters:
            active_filters["file_type"] = file_type

        return self._execute(
            query=question,
            task_type="code_understanding",
            strategy=RetrievalStrategy.HYBRID,
            top_k=top_k,
            filters=active_filters if active_filters else None,
            min_score=min_score,
            rerank=rerank,
            provider=provider,
            model=model,
        )

    def run_investigation(
        self,
        question: str,
        top_k: int = 5,
        file_type: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
        rerank: bool = True,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> EngineeringInvestigationReport:
        """
        Full codebase understanding inquiry returning an EngineeringInvestigationReport.
        """
        rag_resp = self.explain(
            question=question,
            top_k=top_k,
            file_type=file_type,
            filters=filters,
            min_score=min_score,
            rerank=rerank,
            provider=provider,
            model=model,
        )

        title = f"Source Code & Architecture Understanding: {question[:50]}..."

        return self._build_investigation_report(
            title=title,
            question=question,
            rag_response=rag_resp,
            verification_plan=[
                "Review cited source files for complete method implementations and signatures.",
                "Check unit tests covering the explained components for usage patterns.",
            ],
        )
