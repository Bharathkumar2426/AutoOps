"""base.py - Base RAG Workflow Architecture.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphases 7.4 & 7.5)

Provides:
- BaseRAGWorkflow: Common base class connecting specialized engineering workflows
  to the central RAGPipeline, assembling audit-ready EngineeringInvestigationReports.
"""

from typing import Optional, Dict, Any, List

from rag.pipeline.pipeline import RAGPipeline
from rag.pipeline.models import RAGResponse
from rag.retrieval.models import RetrievalStrategy
from rag.reports import EngineeringInvestigationReport, get_embedding_diagnostics


class BaseRAGWorkflow:
    """
    Abstract base workflow wrapping the unified RAGPipeline.
    """

    def __init__(self, rag_pipeline: RAGPipeline) -> None:
        if rag_pipeline is None:
            raise ValueError("rag_pipeline cannot be None")
        self.rag_pipeline = rag_pipeline

    def _execute(
        self,
        query: str,
        task_type: str,
        strategy: RetrievalStrategy = RetrievalStrategy.HYBRID,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
        rerank: bool = True,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> RAGResponse:
        """Helper to invoke underlying RAGPipeline with validated parameters."""
        return self.rag_pipeline.query(
            query=query,
            task_type=task_type,
            strategy=strategy,
            top_k=top_k,
            filters=filters,
            min_score=min_score,
            rerank=rerank,
            provider=provider,
            model=model,
        )

    def _build_investigation_report(
        self,
        title: str,
        question: str,
        rag_response: RAGResponse,
        suggested_fixes: Optional[List[str]] = None,
        verification_plan: Optional[List[str]] = None,
    ) -> EngineeringInvestigationReport:
        """
        Transforms a RAGResponse into a standardized EngineeringInvestigationReport.
        """
        # Format supporting evidence with excerpts and scores
        supporting_evidence: List[Dict[str, Any]] = []
        for ev in rag_response.evidence:
            first_lines = "\n".join(ev.text.splitlines()[:5])
            supporting_evidence.append({
                "chunk_id": ev.chunk_id,
                "document_id": ev.document_id,
                "source_path": ev.source_path,
                "score": ev.score,
                "strategy": ev.strategy.value if hasattr(ev.strategy, "value") else str(ev.strategy),
                "excerpt": first_lines,
            })

        # Fetch embedding model diagnostics from retrieval service
        emb_model = getattr(self.rag_pipeline.retrieval_service, "embedding_model", None)
        emb_diag = get_embedding_diagnostics(emb_model)

        # Baseline verification plan if not provided
        v_plan = list(verification_plan) if verification_plan else []
        if not v_plan:
            v_plan = [
                "Run unit and regression test suite locally to verify current behavior.",
                "Inspect cited source code and configuration files for discrepancies.",
                "Review runtime dependency availability before restarting services.",
            ]

        # Baseline suggested fixes if not provided
        fixes = list(suggested_fixes) if suggested_fixes else []
        if not fixes and rag_response.hypotheses:
            fixes.append(f"Consider addressing hypothesis: {rag_response.hypotheses[0]}")

        return EngineeringInvestigationReport(
            title=title,
            question=question,
            summary=rag_response.answer,
            observed_facts=rag_response.facts,
            supporting_evidence=supporting_evidence,
            relevant_files=rag_response.sources,
            possible_root_causes=rag_response.hypotheses,
            evidence_sufficiency=rag_response.evidence_sufficiency,
            recommended_diagnostic_steps=rag_response.recommended_actions,
            suggested_fixes=fixes,
            verification_plan=v_plan,
            warnings=rag_response.warnings,
            provider=rag_response.provider,
            model=rag_response.model,
            is_simulated=rag_response.is_simulated,
            embedding_diagnostics=emb_diag,
            execution_metadata=rag_response.execution_metadata,
            created_at=rag_response.created_at,
        )
