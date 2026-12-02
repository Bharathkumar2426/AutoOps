"""task.py - EngineeringTask ORM Model.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import List, Optional
from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from ..base import Base, TimestampMixin, generate_uuid
from ..exceptions import PersistenceValidationError


class EngineeringTask(Base, TimestampMixin):
    """
    Represents a software engineering task (e.g., debugging, code_analysis,
    testing, performance_investigation, rag_investigation, maintenance).
    """

    __tablename__ = "engineering_tasks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    workspace_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("workspaces.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    task_type: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    priority: Mapped[str] = mapped_column(String(50), default="medium", nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(50), default="pending", nullable=False, index=True)

    # Relationships
    project: Mapped["Project"] = relationship("Project", back_populates="tasks")
    workspace: Mapped[Optional["Workspace"]] = relationship("Workspace", back_populates="tasks")
    agent_runs: Mapped[List["AgentRun"]] = relationship(
        "AgentRun",
        back_populates="task",
        cascade="all, delete-orphan",
    )
    approval_requests: Mapped[List["ApprovalRequest"]] = relationship(
        "ApprovalRequest",
        back_populates="task",
        cascade="all, delete-orphan",
    )
    investigation_reports: Mapped[List["InvestigationReport"]] = relationship(
        "InvestigationReport",
        back_populates="task",
        cascade="all, delete-orphan",
    )
    # Audit events are NEVER deleted by cascading task deletion
    audit_events: Mapped[List["AuditEvent"]] = relationship(
        "AuditEvent",
        back_populates="task",
        passive_deletes=True,
    )

    @validates("project_id", "title", "task_type", "priority", "status")
    def _validate_required(self, key: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PersistenceValidationError(f"EngineeringTask.{key} must be a non-empty string.")
        return value.strip()
