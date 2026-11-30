"""__init__.py - Safety, Human Approvals, and Audit Subsystem.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.4)
"""

from .redaction import redact_secrets, contains_secrets
from .audit import AuditEventType, AuditEvent, AuditLogger
from .approvals import (
    ActionType,
    ApprovalStatus,
    RiskLevel,
    ApprovalError,
    ApprovalExpiredError,
    ApprovalRejectedError,
    ApprovalRequest,
    HumanApprovalManager,
)

__all__ = [
    "redact_secrets",
    "contains_secrets",
    "AuditEventType",
    "AuditEvent",
    "AuditLogger",
    "ActionType",
    "ApprovalStatus",
    "RiskLevel",
    "ApprovalError",
    "ApprovalExpiredError",
    "ApprovalRejectedError",
    "ApprovalRequest",
    "HumanApprovalManager",
]
