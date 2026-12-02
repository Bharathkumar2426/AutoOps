"""audit.py - AuditEvent ORM Model.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from datetime import datetime
from typing import Any, Dict, Optional
from sqlalchemy import DateTime, ForeignKey, JSON, String
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from ..base import Base, generate_uuid, utc_now
from ..exceptions import PersistenceValidationError


class AuditEvent(Base):
    """
    Immutable audit trail record for engineering actions and approval decisions.
    Foreign keys use SET NULL so audit history is never deleted via cascade.
    """

    __tablename__ = "audit_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    project_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    task_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("engineering_tasks.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    actor_reference: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    resource_type: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    resource_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    event_details: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )

    # Relationships
    project: Mapped[Optional["Project"]] = relationship(
        "Project",
        back_populates="audit_events",
        passive_deletes=True,
    )
    task: Mapped[Optional["EngineeringTask"]] = relationship(
        "EngineeringTask",
        back_populates="audit_events",
        passive_deletes=True,
    )

    @validates("actor_reference", "action", "resource_type", "resource_id")
    def _validate_required(self, key: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PersistenceValidationError(f"AuditEvent.{key} must be a non-empty string.")
        return value.strip()

    @validates("event_details")
    def _validate_details(self, _key: str, value: Any) -> Dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise PersistenceValidationError("AuditEvent.event_details must be a dictionary.")
        return value
