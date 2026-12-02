"""approval_repo.py - ApprovalRequest Repository.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import Any, Dict, List, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..base import utc_now
from ..exceptions import PersistenceValidationError
from ..models.approval import ApprovalRequest
from .base import BaseRepository


class ApprovalRepository(BaseRepository[ApprovalRequest]):
    """Persistence operations for ApprovalRequest entities."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, ApprovalRequest)

    def create(
        self,
        task_id: str,
        requested_action: str,
        proposed_changes_summary: str,
        agent_run_id: Optional[str] = None,
        approval_status: str = "pending",
        action_payload: Optional[Dict[str, Any]] = None,
    ) -> ApprovalRequest:
        req = ApprovalRequest(
            task_id=task_id,
            agent_run_id=agent_run_id,
            requested_action=requested_action,
            proposed_changes_summary=proposed_changes_summary,
            approval_status=approval_status,
            action_payload=action_payload if action_payload is not None else {},
        )
        return self.add(req)

    def list_by_task(self, task_id: str, limit: int = 100, offset: int = 0) -> List[ApprovalRequest]:
        stmt = (
            select(ApprovalRequest)
            .where(ApprovalRequest.task_id == task_id)
            .order_by(ApprovalRequest.requested_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def list_pending(self, task_id: Optional[str] = None, limit: int = 100, offset: int = 0) -> List[ApprovalRequest]:
        stmt = select(ApprovalRequest).where(ApprovalRequest.approval_status == "pending")
        if task_id is not None:
            stmt = stmt.where(ApprovalRequest.task_id == task_id)
        stmt = stmt.order_by(ApprovalRequest.requested_at.asc()).offset(offset).limit(limit)
        return list(self.session.scalars(stmt).all())

    def record_decision(
        self,
        approval_id: str,
        decision: str,
        reviewer_reference: str,
    ) -> ApprovalRequest:
        if decision not in ("approved", "rejected", "expired"):
            raise PersistenceValidationError(
                f"Invalid approval decision '{decision}'. Expected 'approved', 'rejected', or 'expired'."
            )
        if not reviewer_reference or not reviewer_reference.strip():
            raise PersistenceValidationError("reviewer_reference must be a non-empty string.")
        req = self.get_or_raise(approval_id)
        req.approval_status = decision
        req.reviewer_reference = reviewer_reference.strip()
        req.reviewed_at = utc_now()
        self.flush()
        return req
