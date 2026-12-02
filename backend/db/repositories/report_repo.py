"""report_repo.py - InvestigationReport Repository.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import Any, Dict, List, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models.report import InvestigationReport
from .base import BaseRepository


class ReportRepository(BaseRepository[InvestigationReport]):
    """Persistence operations for InvestigationReport entities."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, InvestigationReport)

    def create(
        self,
        project_id: str,
        task_id: str,
        report_type: str,
        title: str,
        summary: str,
        agent_run_id: Optional[str] = None,
        findings: Optional[List[Any]] = None,
        evidence_references: Optional[List[Any]] = None,
        recommendations: Optional[List[Any]] = None,
        confidence_score: Optional[float] = None,
        report_metadata: Optional[Dict[str, Any]] = None,
    ) -> InvestigationReport:
        report = InvestigationReport(
            project_id=project_id,
            task_id=task_id,
            agent_run_id=agent_run_id,
            report_type=report_type,
            title=title,
            summary=summary,
            findings=findings if findings is not None else [],
            evidence_references=evidence_references if evidence_references is not None else [],
            recommendations=recommendations if recommendations is not None else [],
            confidence_score=confidence_score,
            report_metadata=report_metadata if report_metadata is not None else {},
        )
        return self.add(report)

    def list_by_project(self, project_id: str, limit: int = 100, offset: int = 0) -> List[InvestigationReport]:
        stmt = (
            select(InvestigationReport)
            .where(InvestigationReport.project_id == project_id)
            .order_by(InvestigationReport.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def list_by_task(self, task_id: str, limit: int = 100, offset: int = 0) -> List[InvestigationReport]:
        stmt = (
            select(InvestigationReport)
            .where(InvestigationReport.task_id == task_id)
            .order_by(InvestigationReport.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def list_by_type(self, report_type: str, limit: int = 100, offset: int = 0) -> List[InvestigationReport]:
        stmt = (
            select(InvestigationReport)
            .where(InvestigationReport.report_type == report_type)
            .order_by(InvestigationReport.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())
