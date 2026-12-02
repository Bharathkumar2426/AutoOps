"""approval_execution_service.py - Controlled Approval Decision, Execution & Rollback Service.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.4)

Integrates Phase 8.4 AuthorizedWorkspace, HumanApprovalManager, and SafePatcher
with Phase 9.2/9.3 persistence and RBAC authorization.
"""

from typing import Any, Dict, Optional
from sqlalchemy.orm import Session

from agents.safety.approvals import ActionType, ApprovalStatus as AgentApprovalStatus, HumanApprovalManager, RiskLevel
from agents.safety.audit import AuditLogger
from agents.workspace.patcher import PatchApplicationError, SafePatcher
from agents.workspace.workspace import AuthorizedWorkspace, UnauthorizedWorkspaceAccessError

from ..db.base import utc_now
from ..db.exceptions import PersistenceValidationError
from ..db.models import ApprovalRequest, EngineeringTask, User, Workspace
from ..db.repositories import ApprovalRepository, AuditRepository, TaskRepository, WorkspaceRepository
from ..db.services.auth_service import AuthorizationService
from ..security.rbac import Permission


class ApprovalConflictError(Exception):
    """Raised when an approval is in an invalid state for decision, execution, or rollback."""


class ApprovalExecutionService:
    """
    Manages human approval decisions and controlled execution/rollback
    of approved workspace actions through Phase 8.4 safety boundaries.
    """

    def __init__(self, session: Session) -> None:
        self.session = session
        self.authz = AuthorizationService(session)
        self.approvals = ApprovalRepository(session)
        self.tasks = TaskRepository(session)
        self.workspaces = WorkspaceRepository(session)
        self.audits = AuditRepository(session)

    def decide_approval(
        self,
        user: User,
        approval_id: str,
        decision: str,
    ) -> ApprovalRequest:
        """Records an explicit human 'approved' or 'rejected' decision."""
        approval = self.authz.verify_approval_access(user, approval_id, Permission.APPROVAL_REVIEW)
        if approval.approval_status != "pending":
            raise ApprovalConflictError(
                f"Approval request '{approval.id}' is already '{approval.approval_status}'."
            )

        normalized = decision.strip().lower()
        if normalized not in ("approved", "rejected"):
            raise PersistenceValidationError("Decision must be 'approved' or 'rejected'.")

        updated = self.approvals.record_decision(
            approval_id=approval.id,
            decision=normalized,
            reviewer_reference=user.id,
        )
        task = self.tasks.get_or_raise(updated.task_id)
        if normalized == "rejected":
            self.tasks.update_status(task.id, "failed")

        self.audits.record_event(
            project_id=task.project_id,
            task_id=task.id,
            actor_reference=user.id,
            action=f"approval.{normalized}",
            resource_type="approval_request",
            resource_id=updated.id,
            event_details={"requested_action": updated.requested_action},
        )
        self.session.commit()
        return updated

    def _resolve_authorized_workspace(self, task: EngineeringTask) -> AuthorizedWorkspace:
        if not task.workspace_id:
            raise PersistenceValidationError("Task has no associated workspace for action execution.")
        ws: Optional[Workspace] = self.workspaces.get_by_id(task.workspace_id)
        if ws is None:
            raise PersistenceValidationError("Associated workspace could not be found.")
        root_path = (ws.configuration or {}).get("root_path")
        if not root_path or not isinstance(root_path, str):
            raise PersistenceValidationError("Workspace does not configure a valid 'root_path'.")
        return AuthorizedWorkspace(root_path=root_path)

    def execute_approved_action(self, user: User, approval_id: str) -> ApprovalRequest:
        """
        Executes an explicitly approved action using SafePatcher within AuthorizedWorkspace.
        Prevents reuse of rejected, expired, or already-consumed approvals.
        """
        approval = self.authz.verify_approval_access(user, approval_id, Permission.APPROVAL_REVIEW)
        if approval.approval_status != "approved":
            raise ApprovalConflictError(
                f"Cannot execute approval '{approval.id}' with status '{approval.approval_status}'."
            )
        if approval.consumed_at is not None:
            raise ApprovalConflictError(
                f"Approval '{approval.id}' has already been consumed."
            )

        task = self.tasks.get_or_raise(approval.task_id)
        payload: Dict[str, Any] = dict(approval.action_payload or {})
        action_type = str(payload.get("requested_action") or approval.requested_action)

        if action_type != "patch_apply":
            raise PersistenceValidationError(
                f"Unsupported or unsafe action type '{action_type}'. Only 'patch_apply' is permitted."
            )

        file_path = payload.get("file_path")
        modified_content = payload.get("modified_content")
        if not file_path or modified_content is None:
            raise PersistenceValidationError(
                "Approval action_payload must include 'file_path' and 'modified_content'."
            )

        auth_ws = self._resolve_authorized_workspace(task)
        audit_logger = AuditLogger()
        approval_mgr = HumanApprovalManager()
        patcher = SafePatcher(
            workspace=auth_ws,
            approval_manager=approval_mgr,
            audit_logger=audit_logger,
        )

        # Create ProposedPatch (also validates path containment inside AuthorizedWorkspace)
        proposed_patch = patcher.create_proposed_patch(
            file_path=str(file_path),
            modified_content=str(modified_content),
            explanation=str(payload.get("explanation", approval.proposed_changes_summary)),
            expected_impact=str(payload.get("expected_impact", "Approved remediation")),
            task_id=task.id,
        )
        agent_req = patcher.request_patch_approval(
            patch=proposed_patch,
            task_id=task.id,
            requester_id=user.id,
        )
        approval_mgr.approve(
            request_id=agent_req.request_id,
            decided_by=approval.reviewer_reference or user.id,
            reason="Approved via Phase 9.4 workflow API",
        )

        patch_result = patcher.apply_approved_patch(
            patch=proposed_patch,
            approval_request=agent_req,
            task_id=task.id,
        )

        approval.consumed_at = utc_now()
        approval.execution_result = {
            "status": patch_result.status,
            "patch_id": patch_result.patch_id,
            "file_path": patch_result.file_path,
            "backup_id": patch_result.backup_id,
            "original_content": proposed_patch.original_content,
            "unified_diff": proposed_patch.unified_diff,
            "rolled_back": False,
        }
        self.tasks.update_status(task.id, "completed")
        self.audits.record_event(
            project_id=task.project_id,
            task_id=task.id,
            actor_reference=user.id,
            action="approval.executed",
            resource_type="approval_request",
            resource_id=approval.id,
            event_details={
                "patch_id": patch_result.patch_id,
                "file_path": patch_result.file_path,
                "backup_id": patch_result.backup_id,
            },
        )
        self.session.commit()
        return approval

    def rollback_executed_action(self, user: User, approval_id: str) -> ApprovalRequest:
        """
        Rolls back a previously executed patch action using AuthorizedWorkspace safety checks.
        """
        approval = self.authz.verify_approval_access(user, approval_id, Permission.APPROVAL_REVIEW)
        if approval.consumed_at is None or not approval.execution_result:
            raise ApprovalConflictError(
                f"Approval '{approval.id}' has not been executed yet."
            )
        exec_res = dict(approval.execution_result)
        if exec_res.get("rolled_back"):
            raise ApprovalConflictError(
                f"Approval '{approval.id}' has already been rolled back."
            )

        task = self.tasks.get_or_raise(approval.task_id)
        auth_ws = self._resolve_authorized_workspace(task)
        file_path = exec_res["file_path"]
        original_content = exec_res["original_content"]

        safe_path = auth_ws.resolve_safe_path(file_path)
        with open(safe_path, "w", encoding="utf-8") as f:
            f.write(original_content)

        exec_res["rolled_back"] = True
        exec_res["rolled_back_at"] = utc_now().isoformat()
        approval.execution_result = exec_res

        self.audits.record_event(
            project_id=task.project_id,
            task_id=task.id,
            actor_reference=user.id,
            action="approval.rolled_back",
            resource_type="approval_request",
            resource_id=approval.id,
            event_details={
                "patch_id": exec_res.get("patch_id"),
                "file_path": file_path,
            },
        )
        self.session.commit()
        return approval
