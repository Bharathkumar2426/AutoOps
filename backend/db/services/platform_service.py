"""platform_service.py - Persistence Service Layer for AutoOps AI.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)

Coordinates repositories, enforces cross-project boundaries, and records
audit events for critical engineering and approval operations.
"""

from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from ..exceptions import CrossProjectBoundaryError
from ..models import (
    AgentRun,
    ApprovalRequest,
    AuditEvent,
    EngineeringTask,
    InvestigationReport,
    Project,
    User,
    Workspace,
)
from ..repositories import (
    AgentRunRepository,
    ApprovalRepository,
    AuditRepository,
    ProjectRepository,
    ReportRepository,
    TaskRepository,
    UserRepository,
    WorkspaceRepository,
)


class EngineeringPersistenceService:
    """
    High-level persistence coordinator for projects, workspaces, tasks,
    agent runs, approvals, audit events, and investigation reports.
    """

    def __init__(self, session: Session) -> None:
        self.session = session
        self.users = UserRepository(session)
        self.projects = ProjectRepository(session)
        self.workspaces = WorkspaceRepository(session)
        self.tasks = TaskRepository(session)
        self.agent_runs = AgentRunRepository(session)
        self.approvals = ApprovalRepository(session)
        self.audits = AuditRepository(session)
        self.reports = ReportRepository(session)

    # ------------------------------------------------------------------
    # Users & Projects
    # ------------------------------------------------------------------

    def create_user(self, email: str, display_name: str, is_active: bool = True) -> User:
        return self.users.create(email=email, display_name=display_name, is_active=is_active)

    def create_project(
        self,
        name: str,
        owner_user_id: str,
        description: Optional[str] = None,
        repository_url: Optional[str] = None,
        actor_reference: Optional[str] = None,
    ) -> Project:
        self.users.get_or_raise(owner_user_id)
        project = self.projects.create(
            name=name,
            owner_user_id=owner_user_id,
            description=description,
            repository_url=repository_url,
        )
        self.audits.record_event(
            project_id=project.id,
            actor_reference=actor_reference or owner_user_id,
            action="project.created",
            resource_type="project",
            resource_id=project.id,
            event_details={"name": project.name},
        )
        return project

    def create_workspace(
        self,
        project_id: str,
        name: str,
        description: Optional[str] = None,
        configuration: Optional[Dict[str, Any]] = None,
        actor_reference: str = "system",
    ) -> Workspace:
        self.projects.get_or_raise(project_id)
        workspace = self.workspaces.create(
            project_id=project_id,
            name=name,
            description=description,
            configuration=configuration,
        )
        self.audits.record_event(
            project_id=project_id,
            actor_reference=actor_reference,
            action="workspace.created",
            resource_type="workspace",
            resource_id=workspace.id,
            event_details={"name": workspace.name},
        )
        return workspace

    # ------------------------------------------------------------------
    # Engineering Tasks
    # ------------------------------------------------------------------

    def create_task(
        self,
        project_id: str,
        title: str,
        task_type: str,
        workspace_id: Optional[str] = None,
        description: Optional[str] = None,
        priority: str = "medium",
        actor_reference: str = "system",
    ) -> EngineeringTask:
        self.projects.get_or_raise(project_id)
        if workspace_id is not None:
            workspace = self.workspaces.get_or_raise(workspace_id)
            if workspace.project_id != project_id:
                raise CrossProjectBoundaryError(
                    f"Workspace '{workspace_id}' belongs to project '{workspace.project_id}', not '{project_id}'."
                )

        task = self.tasks.create(
            project_id=project_id,
            workspace_id=workspace_id,
            title=title,
            description=description,
            task_type=task_type,
            priority=priority,
        )
        self.audits.record_event(
            project_id=project_id,
            task_id=task.id,
            actor_reference=actor_reference,
            action="task.created",
            resource_type="engineering_task",
            resource_id=task.id,
            event_details={"title": task.title, "task_type": task.task_type, "priority": task.priority},
        )
        return task

    # ------------------------------------------------------------------
    # Agent Runs
    # ------------------------------------------------------------------

    def start_agent_run(
        self,
        task_id: str,
        agent_name: str,
        provider_info: Optional[Dict[str, Any]] = None,
        input_summary: Optional[str] = None,
        execution_metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentRun:
        task = self.tasks.get_or_raise(task_id)
        run = self.agent_runs.create(
            task_id=task.id,
            project_id=task.project_id,
            agent_name=agent_name,
            execution_status="queued",
            provider_info=provider_info,
            input_summary=input_summary,
            execution_metadata=execution_metadata,
        )
        return self.agent_runs.mark_running(run.id)

    def complete_agent_run(
        self,
        run_id: str,
        output_summary: Optional[str] = None,
        execution_metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentRun:
        return self.agent_runs.mark_completed(
            run_id=run_id,
            output_summary=output_summary,
            execution_metadata=execution_metadata,
        )

    def fail_agent_run(self, run_id: str, error_info: str) -> AgentRun:
        return self.agent_runs.mark_failed(run_id=run_id, error_info=error_info)

    # ------------------------------------------------------------------
    # Approval Requests & Audit Trail
    # ------------------------------------------------------------------

    def request_approval(
        self,
        task_id: str,
        requested_action: str,
        proposed_changes_summary: str,
        agent_run_id: Optional[str] = None,
        actor_reference: str = "agent",
    ) -> ApprovalRequest:
        task = self.tasks.get_or_raise(task_id)
        if agent_run_id is not None:
            run = self.agent_runs.get_or_raise(agent_run_id)
            if run.task_id != task.id:
                raise CrossProjectBoundaryError(
                    f"AgentRun '{agent_run_id}' belongs to task '{run.task_id}', not '{task.id}'."
                )

        approval = self.approvals.create(
            task_id=task.id,
            agent_run_id=agent_run_id,
            requested_action=requested_action,
            proposed_changes_summary=proposed_changes_summary,
        )
        self.audits.record_event(
            project_id=task.project_id,
            task_id=task.id,
            actor_reference=actor_reference,
            action="approval.requested",
            resource_type="approval_request",
            resource_id=approval.id,
            event_details={"requested_action": requested_action},
        )
        return approval

    def review_approval(
        self,
        approval_id: str,
        decision: str,
        reviewer_reference: str,
    ) -> ApprovalRequest:
        approval = self.approvals.record_decision(
            approval_id=approval_id,
            decision=decision,
            reviewer_reference=reviewer_reference,
        )
        task = self.tasks.get_or_raise(approval.task_id)
        self.audits.record_event(
            project_id=task.project_id,
            task_id=task.id,
            actor_reference=reviewer_reference,
            action=f"approval.{decision}",
            resource_type="approval_request",
            resource_id=approval.id,
            event_details={"requested_action": approval.requested_action},
        )
        return approval

    # ------------------------------------------------------------------
    # Investigation Reports
    # ------------------------------------------------------------------

    def create_investigation_report(
        self,
        task_id: str,
        report_type: str,
        title: str,
        summary: str,
        agent_run_id: Optional[str] = None,
        findings: Optional[List[Any]] = None,
        evidence_references: Optional[List[Any]] = None,
        recommendations: Optional[List[Any]] = None,
        confidence_score: Optional[float] = None,
        actor_reference: str = "agent",
    ) -> InvestigationReport:
        task = self.tasks.get_or_raise(task_id)
        if agent_run_id is not None:
            run = self.agent_runs.get_or_raise(agent_run_id)
            if run.task_id != task.id or run.project_id != task.project_id:
                raise CrossProjectBoundaryError(
                    f"AgentRun '{agent_run_id}' does not match task '{task.id}' / project '{task.project_id}'."
                )

        report = self.reports.create(
            project_id=task.project_id,
            task_id=task.id,
            agent_run_id=agent_run_id,
            report_type=report_type,
            title=title,
            summary=summary,
            findings=findings,
            evidence_references=evidence_references,
            recommendations=recommendations,
            confidence_score=confidence_score,
        )
        self.audits.record_event(
            project_id=task.project_id,
            task_id=task.id,
            actor_reference=actor_reference,
            action="report.created",
            resource_type="investigation_report",
            resource_id=report.id,
            event_details={"report_type": report.report_type, "title": report.title},
        )
        return report

    def get_project_audit_history(self, project_id: str, limit: int = 100) -> List[AuditEvent]:
        return self.audits.list_by_project(project_id=project_id, limit=limit)
