"""workspace.py - Workspace ORM Model.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import Any, Dict, List, Optional
from sqlalchemy import ForeignKey, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from ..base import Base, TimestampMixin, generate_uuid
from ..exceptions import PersistenceValidationError


class Workspace(Base, TimestampMixin):
    """Represents a project workspace configuration (local directory, branch, or sandbox)."""

    __tablename__ = "workspaces"
    __table_args__ = (
        UniqueConstraint("project_id", "name", name="uq_workspaces_project_name"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    configuration: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    # Relationships
    project: Mapped["Project"] = relationship("Project", back_populates="workspaces")
    tasks: Mapped[List["EngineeringTask"]] = relationship(
        "EngineeringTask",
        back_populates="workspace",
    )

    @validates("name", "project_id")
    def _validate_required(self, key: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PersistenceValidationError(f"Workspace.{key} must be a non-empty string.")
        return value.strip()

    @validates("configuration")
    def _validate_configuration(self, _key: str, value: Any) -> Dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise PersistenceValidationError("Workspace.configuration must be a JSON-compatible dictionary.")
        return value
