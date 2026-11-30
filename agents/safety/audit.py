"""audit.py - Central Security and Operations Audit Logger.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.4)

Provides:
- AuditEventType: Standard categories of security and operational agent events.
- AuditEvent: Immutable record of an action, decision, command, or file modification.
- AuditLogger: Thread-safe repository recording audit events with automatic secret redaction.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import enum
import time
import uuid
import threading

from .redaction import redact_secrets


class AuditEventType(str, enum.Enum):
    """Categorization of auditable engineering actions."""
    WORKSPACE_ACCESS = "workspace_access"
    COMMAND_REQUESTED = "command_requested"
    COMMAND_EXECUTED = "command_executed"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_DECISION = "approval_decision"
    PATCH_PROPOSED = "patch_proposed"
    PATCH_APPLIED = "patch_applied"
    PATCH_ROLLBACK = "patch_rollback"
    VERIFICATION_RUN = "verification_run"
    SECURITY_VIOLATION = "security_violation"


@dataclass
class AuditEvent:
    """
    Individual audit event recording an action taken by an agent or human operator.
    """
    event_id: str
    task_id: str
    event_type: AuditEventType
    actor_id: str
    action: str
    status: str
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes audit event to dictionary."""
        return {
            "event_id": self.event_id,
            "task_id": self.task_id,
            "event_type": self.event_type.value,
            "actor_id": self.actor_id,
            "action": self.action,
            "status": self.status,
            "details": self.details,
            "timestamp": self.timestamp,
        }


class AuditLogger:
    """
    Thread-safe audit logger preserving complete operational history.
    Guarantees automatic credential and secret redaction.
    """

    def __init__(self) -> None:
        self._events: List[AuditEvent] = []
        self._lock = threading.RLock()

    def _sanitize_details(self, data: Any) -> Any:
        """Recursively sanitizes secrets from details payload."""
        if isinstance(data, str):
            return redact_secrets(data)
        elif isinstance(data, dict):
            return {k: self._sanitize_details(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._sanitize_details(item) for item in data]
        return data

    def log(
        self,
        task_id: str,
        event_type: AuditEventType,
        actor_id: str,
        action: str,
        status: str = "success",
        details: Optional[Dict[str, Any]] = None,
    ) -> AuditEvent:
        """Records a new audit event with sanitized details."""
        clean_details = self._sanitize_details(details or {})
        event = AuditEvent(
            event_id=f"audit_{uuid.uuid4().hex[:8]}",
            task_id=task_id,
            event_type=event_type,
            actor_id=actor_id,
            action=action,
            status=status,
            details=clean_details,
        )
        with self._lock:
            self._events.append(event)
        return event

    def get_events_for_task(self, task_id: str) -> List[AuditEvent]:
        """Returns all audit events associated with a task_id."""
        with self._lock:
            return [e for e in self._events if e.task_id == task_id]

    def export_audit_log(self, task_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Exports audit events as serialized dictionaries."""
        with self._lock:
            events = [e for e in self._events if task_id is None or e.task_id == task_id]
            return [e.to_dict() for e in events]

    def clear(self) -> None:
        """Clears audit events (primarily for testing)."""
        with self._lock:
            self._events.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)

    def __bool__(self) -> bool:
        """AuditLogger instance is always truthy, regardless of event count."""
        return True
