"""approval.py - ApprovalRequest ORM Model.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from datetime import datetime
from typing import Any, Dict, Optional
from sqlalchemy import DateTime, ForeignKey, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from ..base import Base, generate_uuid, utc_now
from ..exceptions import PersistenceValidationError


class ApprovalRequest(Base):
    """Represents a human-in-the-loop approval request for controlled engineering actions."""

    __tablename__ = "approval_requests"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    task_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("engineering_tasks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    agent_run_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("agent_runs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    requested_action: Mapped[str] = mapped_column(String(255), nullable=False)
    proposed_changes_summary: Mapped[str] = mapped_column(Text, nullable=False)
    approval_status: Mapped[str] = mapped_column(String(50), default="pending", nullable=False, index=True)
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    reviewer_reference: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    action_payload: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    execution_result: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    consumed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships
    task: Mapped["EngineeringTask"] = relationship("EngineeringTask", back_populates="approval_requests")
    agent_run: Mapped[Optional["AgentRun"]] = relationship("AgentRun", back_populates="approval_requests")

    @validates("task_id", "requested_action", "proposed_changes_summary", "approval_status")
    def _validate_required(self, key: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PersistenceValidationError(f"ApprovalRequest.{key} must be a non-empty string.")
        return value.strip()
