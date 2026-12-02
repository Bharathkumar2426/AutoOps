"""agent_run_repo.py - AgentRun Repository.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import Any, Dict, List, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..base import utc_now
from ..models.agent_run import AgentRun
from .base import BaseRepository


class AgentRunRepository(BaseRepository[AgentRun]):
    """Persistence operations for AgentRun entities."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, AgentRun)

    def create(
        self,
        task_id: str,
        project_id: str,
        agent_name: str,
        execution_status: str = "queued",
        provider_info: Optional[Dict[str, Any]] = None,
        input_summary: Optional[str] = None,
        execution_metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentRun:
        run = AgentRun(
            task_id=task_id,
            project_id=project_id,
            agent_name=agent_name,
            execution_status=execution_status,
            provider_info=provider_info if provider_info is not None else {},
            input_summary=input_summary,
            execution_metadata=execution_metadata if execution_metadata is not None else {},
        )
        return self.add(run)

    def list_by_task(self, task_id: str, limit: int = 100, offset: int = 0) -> List[AgentRun]:
        stmt = (
            select(AgentRun)
            .where(AgentRun.task_id == task_id)
            .order_by(AgentRun.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def list_by_project(self, project_id: str, limit: int = 100, offset: int = 0) -> List[AgentRun]:
        stmt = (
            select(AgentRun)
            .where(AgentRun.project_id == project_id)
            .order_by(AgentRun.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def mark_running(self, run_id: str) -> AgentRun:
        run = self.get_or_raise(run_id)
        run.execution_status = "running"
        run.started_at = run.started_at or utc_now()
        self.flush()
        return run

    def mark_completed(
        self,
        run_id: str,
        output_summary: Optional[str] = None,
        execution_metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentRun:
        run = self.get_or_raise(run_id)
        run.execution_status = "completed"
        run.completed_at = utc_now()
        if output_summary is not None:
            run.output_summary = output_summary
        if execution_metadata is not None:
            run.execution_metadata = execution_metadata
        self.flush()
        return run

    def mark_failed(self, run_id: str, error_info: str) -> AgentRun:
        run = self.get_or_raise(run_id)
        run.execution_status = "failed"
        run.completed_at = utc_now()
        run.error_info = error_info
        self.flush()
        return run
