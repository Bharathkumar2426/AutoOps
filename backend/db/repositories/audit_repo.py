"""audit_repo.py - AuditEvent Repository.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import Any, Dict, List, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models.audit import AuditEvent
from .base import BaseRepository


class AuditRepository(BaseRepository[AuditEvent]):
    """Persistence operations for AuditEvent entities (append-only audit trail)."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, AuditEvent)

    def record_event(
        self,
        actor_reference: str,
        action: str,
        resource_type: str,
        resource_id: str,
        project_id: Optional[str] = None,
        task_id: Optional[str] = None,
        event_details: Optional[Dict[str, Any]] = None,
    ) -> AuditEvent:
        event = AuditEvent(
            project_id=project_id,
            task_id=task_id,
            actor_reference=actor_reference,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            event_details=event_details if event_details is not None else {},
        )
        return self.add(event)

    def list_by_project(self, project_id: str, limit: int = 100, offset: int = 0) -> List[AuditEvent]:
        stmt = (
            select(AuditEvent)
            .where(AuditEvent.project_id == project_id)
            .order_by(AuditEvent.timestamp.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def list_by_task(self, task_id: str, limit: int = 100, offset: int = 0) -> List[AuditEvent]:
        stmt = (
            select(AuditEvent)
            .where(AuditEvent.task_id == task_id)
            .order_by(AuditEvent.timestamp.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def list_by_actor(self, actor_reference: str, limit: int = 100, offset: int = 0) -> List[AuditEvent]:
        stmt = (
            select(AuditEvent)
            .where(AuditEvent.actor_reference == actor_reference)
            .order_by(AuditEvent.timestamp.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())
