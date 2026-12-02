"""project.py - Project ORM Model.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import TYPE_CHECKING, List, Optional
from sqlalchemy import ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from ..base import Base, TimestampMixin, generate_uuid
from ..exceptions import PersistenceValidationError

if TYPE_CHECKING:
    from .agent_run import AgentRun
    from .audit import AuditEvent
    from .project_member import ProjectMember
    from .report import InvestigationReport
    from .task import EngineeringTask
    from .user import User
    from .workspace import Workspace


class Project(Base, TimestampMixin):
    """Represents a software engineering project managed by AutoOps."""

    __tablename__ = "projects"
    __table_args__ = (
        UniqueConstraint("owner_user_id", "name", name="uq_projects_owner_name"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    repository_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    owner_user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(50), default="active", nullable=False, index=True)

    # Relationships
    owner: Mapped["User"] = relationship("User", back_populates="projects")
    members: Mapped[List["ProjectMember"]] = relationship(
        "ProjectMember",
        back_populates="project",
        cascade="all, delete-orphan",
    )
    workspaces: Mapped[List["Workspace"]] = relationship(
        "Workspace",
        back_populates="project",
        cascade="all, delete-orphan",
    )
    tasks: Mapped[List["EngineeringTask"]] = relationship(
        "EngineeringTask",
        back_populates="project",
        cascade="all, delete-orphan",
    )
    agent_runs: Mapped[List["AgentRun"]] = relationship(
        "AgentRun",
        back_populates="project",
        cascade="all, delete-orphan",
    )
    investigation_reports: Mapped[List["InvestigationReport"]] = relationship(
        "InvestigationReport",
        back_populates="project",
        cascade="all, delete-orphan",
    )
    # Audit events are NEVER deleted by cascading project deletion
    audit_events: Mapped[List["AuditEvent"]] = relationship(
        "AuditEvent",
        back_populates="project",
        passive_deletes=True,
    )

    @validates("name", "status", "owner_user_id")
    def _validate_required(self, key: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PersistenceValidationError(f"Project.{key} must be a non-empty string.")
        return value.strip()
