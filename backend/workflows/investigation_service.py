"""investigation_service.py - Integrated RAG & Multi-Agent Investigation Service.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.4)

Reuses existing Phase 7 RAG (RepositoryIndexer, RetrievalService, RAGPipeline)
and Phase 8 MultiAgentOrchestrator + SpecializedAgents without duplicating them.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from agents.collaboration.orchestrator import MultiAgentOrchestrator
from agents.core.task import AgentTask, TaskPriority
from agents.specialized.code_analysis import CodeAnalysisAgent
from agents.specialized.coordinator import CoordinatorAgent
from agents.specialized.debugging import DebuggingAgent
from agents.specialized.log_analysis import LogAnalysisAgent
from agents.specialized.testing import TestingAgent
from agents.workspace.workspace import AuthorizedWorkspace
from rag.pipeline.pipeline import DeterministicMockLLMProvider, RAGPipeline
from rag.repository_indexer import RepositoryIndexer
from rag.retrieval.service import RetrievalService

from ..config import BackendSettings
from ..db.models import AgentRun, ApprovalRequest, EngineeringTask, InvestigationReport, Workspace
from ..db.services.platform_service import EngineeringPersistenceService
from .autonomous_rca_service import AutonomousRCAService
from .github_ingestion_service import GitHubRepositoryService
from .intelligence_service import OperationalIntelligenceService
from .log_intelligence_service import LogIntelligenceService
from .website_analysis_service import WebsiteAnalysisService

logger = logging.getLogger(__name__)


_PRIORITY_MAP = {
    "low": TaskPriority.LOW,
    "medium": TaskPriority.MEDIUM,
    "high": TaskPriority.HIGH,
    "critical": TaskPriority.CRITICAL,
}


class InvestigationOrchestrationService:
    """
    Coordinates end-to-end engineering task investigation using authorized
    project workspace evidence, RAG retrieval, and multi-agent orchestration.
    """

    def __init__(self, session: Session, settings: BackendSettings) -> None:
        self.session = session
        self.settings = settings
        self.persistence = EngineeringPersistenceService(session)

    def _build_orchestrator(self) -> MultiAgentOrchestrator:
        orchestrator = MultiAgentOrchestrator(coordinator=CoordinatorAgent())
        orchestrator.register_agent(TestingAgent())
        orchestrator.register_agent(LogAnalysisAgent())
        orchestrator.register_agent(CodeAnalysisAgent())
        orchestrator.register_agent(DebuggingAgent())
        return orchestrator

    def _collect_rag_evidence(
        self,
        task: EngineeringTask,
        workspace: Optional[Workspace],
    ) -> Tuple[List[Dict[str, Any]], List[str], List[str], Optional[str]]:
        """
        Retrieves authorized project evidence via RepositoryIndexer + RAGPipeline.
        Returns (evidence_items, evidence_references, limitations, rag_summary).
        """
        limitations: List[str] = []
        evidence_items: List[Dict[str, Any]] = []
        evidence_refs: List[str] = []
        rag_summary: Optional[str] = None

        query_text = f"{task.title}. {task.description or ''}".strip()
        gh_items, gh_summary = GitHubRepositoryService(
            session=self.session,
            settings=self.settings,
        ).retrieve_project_repository_context(
            project_id=task.project_id,
            query=query_text,
            top_k=5,
        )
        for item in gh_items:
            evidence_items.append(item)
            ref = f"{item['repository']}@{item['branch']}:{item['source_file']}#{item['chunk_id']}"
            if ref not in evidence_refs:
                evidence_refs.append(ref)
        if gh_summary:
            rag_summary = gh_summary

        web_items, web_summary = WebsiteAnalysisService(
            session=self.session,
            settings=self.settings,
        ).retrieve_project_website_context(
            project_id=task.project_id,
            query=query_text,
            top_k=5,
        )
        for item in web_items:
            evidence_items.append(item)
            ref = f"website:{item['page_url']}#{item['chunk_id']}"
            if ref not in evidence_refs:
                evidence_refs.append(ref)
        if web_summary:
            rag_summary = f"{rag_summary}\n{web_summary}" if rag_summary else web_summary

        lp_items, lp_summary = LogIntelligenceService(
            session=self.session,
            settings=self.settings,
        ).retrieve_project_log_and_perf_context(
            project_id=task.project_id,
            query=query_text,
            top_k=5,
        )
        for item in lp_items:
            evidence_items.append(item)
            ref = (
                f"log:{item['log_id']}"
                if item.get("source_type") == "log_intelligence"
                else f"perf:{item.get('test_id')}"
            )
            if ref not in evidence_refs:
                evidence_refs.append(ref)
        if lp_summary:
            rag_summary = f"{rag_summary}\n{lp_summary}" if rag_summary else lp_summary

        root_path = (workspace.configuration or {}).get("root_path") if workspace else None
        if not root_path or not isinstance(root_path, str) or not os.path.isdir(root_path):
            if not evidence_items:
                limitations.append(
                    "No accessible local workspace directory or indexed GitHub repository is configured for this task; "
                    "source files and logs were not scanned."
                )
            return evidence_items, evidence_refs, limitations, rag_summary

        # Enforce Phase 8.4 AuthorizedWorkspace boundary validation
        auth_ws = AuthorizedWorkspace(root_path=root_path)
        indexer = RepositoryIndexer()
        index_summary = indexer.index_repository(auth_ws.root_path)

        if index_summary.total_chunks == 0:
            limitations.append(
                "Configured workspace contained no indexable source or log files."
            )
            return evidence_items, evidence_refs, limitations, rag_summary

        retrieval_service = RetrievalService(
            vector_store=indexer.vector_store,
            embedding_model=indexer.embedding_model,
        )
        rag_pipeline = RAGPipeline(
            retrieval_service=retrieval_service,
            default_provider=self.settings.default_llm_provider,
        )

        query_text = f"{task.title}. {task.description or ''}".strip()
        rag_response = rag_pipeline.query(query=query_text, top_k=5)
        rag_summary = rag_response.answer

        for chunk in rag_response.evidence:
            source_file = getattr(chunk, "source_path", None) or (
                getattr(chunk, "metadata", {}) or {}
            ).get("source", "workspace")
            evidence_items.append(
                {
                    "source_file": source_file,
                    "chunk_id": chunk.chunk_id,
                    "score": round(float(chunk.score), 4),
                    "snippet": (getattr(chunk, "text", "") or "")[:300],
                }
            )
            ref = f"{source_file}#{chunk.chunk_id}"
            if ref not in evidence_refs:
                evidence_refs.append(ref)

        if not evidence_items:
            limitations.append(
                "Workspace was indexed, but no evidence chunks matched the investigation query."
            )

        return evidence_items, evidence_refs, limitations, rag_summary

    def execute_investigation(
        self,
        task: EngineeringTask,
        agent_run: AgentRun,
        actor_reference: str,
        proposed_patch: Optional[Dict[str, Any]] = None,
    ) -> Tuple[InvestigationReport, Optional[ApprovalRequest]]:
        """
        Executes RAG evidence collection + multi-agent orchestration and persists
        the resulting InvestigationReport (and pending ApprovalRequest if proposed).
        """
        workspace: Optional[Workspace] = None
        if task.workspace_id:
            workspace = self.persistence.workspaces.get_by_id(task.workspace_id)

        evidence_items, evidence_refs, limitations, rag_summary = self._collect_rag_evidence(
            task=task,
            workspace=workspace,
        )

        # Build AgentTask with only authorized, retrieved evidence
        agent_task = AgentTask(
            task_id=task.id,
            description=task.description or task.title,
            objective=task.title,
            priority=_PRIORITY_MAP.get(task.priority.lower(), TaskPriority.MEDIUM),
            context_hints={
                "project_id": task.project_id,
                "workspace_id": task.workspace_id,
                "task_type": task.task_type,
                "evidence_count": len(evidence_items),
                "rag_evidence": evidence_items,
                "rag_summary": rag_summary,
            },
        )

        orchestrator = self._build_orchestrator()
        collab_result = orchestrator.orchestrate(agent_task)
        orch_report = collab_result.report

        findings: List[Dict[str, Any]] = []
        if evidence_items:
            findings.append(
                {
                    "category": "rag_evidence",
                    "statement": f"Retrieved {len(evidence_items)} matching evidence chunk(s) from authorized workspace.",
                    "sources": evidence_refs,
                }
            )

        for subtask_id, st_res in (orch_report.subtask_results if orch_report else {}).items():
            findings.append(
                {
                    "category": "agent_subtask",
                    "subtask_id": subtask_id,
                    "title": st_res.get("title", subtask_id),
                    "assigned_role": st_res.get("assigned_role", "unknown"),
                    "status": st_res.get("status", "unknown"),
                    "details": st_res.get("findings") or {},
                }
            )

        hypotheses: List[str] = []
        rca = orch_report.root_cause_analysis if orch_report else {}
        if isinstance(rca, dict):
            for key, val in rca.items():
                if val:
                    hypotheses.append(f"{key}: {val}")
        if not hypotheses:
            hypotheses.append(
                "Root-cause hypothesis requires additional runtime logs or reproduction traces."
                if limitations
                else "Correlated findings across specialized agents point to the referenced components."
            )

        recommendations: List[str] = []
        rec_rem = orch_report.recommended_remediation if orch_report else {}
        if isinstance(rec_rem, dict):
            for key, val in rec_rem.items():
                if val:
                    recommendations.append(f"{key}: {val}")
        if not recommendations:
            recommendations.append("Review retrieved evidence and verify with targeted unit tests.")

        confidence = 0.82 if evidence_items else 0.45
        summary = (
            orch_report.summary
            if orch_report and orch_report.summary
            else f"Completed {task.task_type} investigation for '{task.title}'."
        )
        if rag_summary:
            summary = f"{summary}\n\nRAG Evidence Summary:\n{rag_summary}"

        provider_info = {
            "provider": self.settings.default_llm_provider,
            "model": self.settings.default_llm_model or "autoops-mock-rag-v1",
            "simulated": self.settings.default_llm_provider == "mock",
        }
        exec_metadata = {
            "duration_seconds": round(collab_result.duration_seconds, 4),
            "subtasks_total": len(orch_report.subtask_results) if orch_report else 0,
            "evidence_chunks_retrieved": len(evidence_items),
            "participating_agents": orch_report.participating_agents if orch_report else [],
        }

        try:
            ml_nlp_intelligence = OperationalIntelligenceService().enrich_investigation_context(
                task_title=task.title,
                task_description=task.description or "",
                evidence_items=evidence_items,
            )
        except Exception as exc:
            ml_nlp_intelligence = {
                "status": "unavailable",
                "error": f"Operational intelligence unavailable: {type(exc).__name__}",
            }

        try:
            autonomous_rca = AutonomousRCAService(self.session).analyze(
                project_id=task.project_id,
                task_title=task.title,
                task_description=task.description or "",
                rag_evidence=evidence_items,
                limitations=limitations,
            )
        except Exception as exc:
            autonomous_rca = {
                "correlation_note": "Autonomous RCA encountered a partial failure.",
                "ranked_hypotheses": [],
                "timeline": [],
                "missing_evidence": limitations,
                "unresolved_questions": [f"Autonomous RCA unavailable: {type(exc).__name__}"],
                "prioritized_recommendations": [],
                "unavailable_sources": [type(exc).__name__],
            }

        report = self.persistence.reports.create(
            project_id=task.project_id,
            task_id=task.id,
            agent_run_id=agent_run.id,
            report_type=task.task_type,
            title=f"Investigation Report: {task.title}",
            summary=summary,
            findings=findings,
            evidence_references=evidence_refs,
            recommendations=recommendations,
            confidence_score=confidence,
            report_metadata={
                "task_description": task.description or task.title,
                "root_cause_hypotheses": hypotheses,
                "supporting_evidence": evidence_items,
                "limitations": limitations,
                "provider_info": provider_info,
                "execution_metadata": exec_metadata,
                "ml_nlp_intelligence": ml_nlp_intelligence,
                "autonomous_rca": autonomous_rca,
            },
        )

        self.persistence.audits.record_event(
            project_id=task.project_id,
            task_id=task.id,
            actor_reference=actor_reference,
            action="investigation.report_generated",
            resource_type="investigation_report",
            resource_id=report.id,
            event_details={"agent_run_id": agent_run.id, "evidence_count": len(evidence_items)},
        )

        approval_req: Optional[ApprovalRequest] = None
        if proposed_patch:
            approval_req = self.persistence.approvals.create(
                task_id=task.id,
                agent_run_id=agent_run.id,
                requested_action=str(proposed_patch.get("requested_action", "patch_apply")),
                proposed_changes_summary=str(
                    proposed_patch.get("summary", "Proposed workspace modification awaiting human approval.")
                ),
                action_payload=proposed_patch,
            )
            self.persistence.audits.record_event(
                project_id=task.project_id,
                task_id=task.id,
                actor_reference=actor_reference,
                action="approval.requested",
                resource_type="approval_request",
                resource_id=approval_req.id,
                event_details={"requested_action": approval_req.requested_action},
            )

        return report, approval_req
