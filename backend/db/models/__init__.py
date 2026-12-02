"""models/__init__.py - ORM Model Exports & Cross-Project Boundary Integrity Enforcement.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from sqlalchemy import event
from sqlalchemy.orm import Session

from ..exceptions import CrossProjectBoundaryError
from .user import User
from .project import Project
from .project_member import ProjectMember
from .refresh_token import RefreshToken
from .workspace import Workspace
from .task import EngineeringTask
from .agent_run import AgentRun
from .approval import ApprovalRequest
from .audit import AuditEvent
from .report import InvestigationReport


def _resolve_workspace_project_id(session: Session, workspace_id: str) -> str | None:
    ws = session.get(Workspace, workspace_id)
    return ws.project_id if ws is not None else None


def _resolve_task_project_id(session: Session, task_id: str) -> str | None:
    task = session.get(EngineeringTask, task_id)
    return task.project_id if task is not None else None


def _resolve_agent_run(session: Session, agent_run_id: str) -> AgentRun | None:
    return session.get(AgentRun, agent_run_id)


@event.listens_for(Session, "before_flush")
def _enforce_cross_project_boundaries(session: Session, _flush_context, _instances) -> None:
    """
    Prevents workspace, task, agent run, approval request, audit event, and
    investigation report relationships from crossing project boundaries.
    """
    pending = list(session.new) + list(session.dirty)

    for obj in pending:
        if isinstance(obj, EngineeringTask) and obj.workspace_id:
            ws_project_id = (
                obj.workspace.project_id
                if obj.workspace is not None
                else _resolve_workspace_project_id(session, obj.workspace_id)
            )
            if ws_project_id is not None and ws_project_id != obj.project_id:
                raise CrossProjectBoundaryError(
                    f"Task project_id '{obj.project_id}' does not match workspace project_id '{ws_project_id}'."
                )

        elif isinstance(obj, AgentRun):
            task_project_id = (
                obj.task.project_id
                if obj.task is not None
                else _resolve_task_project_id(session, obj.task_id)
            )
            if task_project_id is not None and task_project_id != obj.project_id:
                raise CrossProjectBoundaryError(
                    f"AgentRun project_id '{obj.project_id}' does not match task project_id '{task_project_id}'."
                )

        elif isinstance(obj, ApprovalRequest) and obj.agent_run_id:
            run = obj.agent_run if obj.agent_run is not None else _resolve_agent_run(session, obj.agent_run_id)
            if run is not None and run.task_id != obj.task_id:
                raise CrossProjectBoundaryError(
                    f"ApprovalRequest task_id '{obj.task_id}' does not match agent_run task_id '{run.task_id}'."
                )

        elif isinstance(obj, InvestigationReport):
            task_project_id = (
                obj.task.project_id
                if obj.task is not None
                else _resolve_task_project_id(session, obj.task_id)
            )
            if task_project_id is not None and task_project_id != obj.project_id:
                raise CrossProjectBoundaryError(
                    f"InvestigationReport project_id '{obj.project_id}' does not match task project_id '{task_project_id}'."
                )
            if obj.agent_run_id:
                run = obj.agent_run if obj.agent_run is not None else _resolve_agent_run(session, obj.agent_run_id)
                if run is not None:
                    if run.project_id != obj.project_id:
                        raise CrossProjectBoundaryError(
                            f"InvestigationReport project_id '{obj.project_id}' does not match agent_run project_id '{run.project_id}'."
                        )
                    if run.task_id != obj.task_id:
                        raise CrossProjectBoundaryError(
                            f"InvestigationReport task_id '{obj.task_id}' does not match agent_run task_id '{run.task_id}'."
                        )

        elif isinstance(obj, AuditEvent) and obj.project_id and obj.task_id:
            task_project_id = (
                obj.task.project_id
                if obj.task is not None
                else _resolve_task_project_id(session, obj.task_id)
            )
            if task_project_id is not None and task_project_id != obj.project_id:
                raise CrossProjectBoundaryError(
                    f"AuditEvent project_id '{obj.project_id}' does not match task project_id '{task_project_id}'."
                )


__all__ = [
    "User",
    "Project",
    "ProjectMember",
    "RefreshToken",
    "Workspace",
    "EngineeringTask",
    "AgentRun",
    "ApprovalRequest",
    "AuditEvent",
    "InvestigationReport",
]
