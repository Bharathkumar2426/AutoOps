"""db/__init__.py - Database & Persistence Layer Package for AutoOps AI.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from .base import Base, TimestampMixin, generate_uuid, utc_now
from .engine import (
    DatabaseManager,
    create_db_engine,
    get_db_manager,
    reset_db_manager,
)
from .exceptions import (
    CrossProjectBoundaryError,
    DatabaseError,
    DuplicateEntityError,
    EntityNotFoundError,
    IntegrityViolationError,
    PersistenceValidationError,
)
from .models import (
    AgentRun,
    ApprovalRequest,
    AuditEvent,
    EngineeringTask,
    EvaluationRun,
    InvestigationReport,
    Project,
    ProjectMember,
    RefreshToken,
    User,
    Workspace,
)
from .services import AuthService, AuthorizationService, EngineeringPersistenceService

__all__ = [
    "Base",
    "TimestampMixin",
    "generate_uuid",
    "utc_now",
    "DatabaseManager",
    "create_db_engine",
    "get_db_manager",
    "reset_db_manager",
    "DatabaseError",
    "EntityNotFoundError",
    "DuplicateEntityError",
    "IntegrityViolationError",
    "CrossProjectBoundaryError",
    "PersistenceValidationError",
    "User",
    "Project",
    "ProjectMember",
    "RefreshToken",
    "Workspace",
    "EngineeringTask",
    "EvaluationRun",
    "AgentRun",
    "ApprovalRequest",
    "AuditEvent",
    "InvestigationReport",
    "EngineeringPersistenceService",
    "AuthService",
    "AuthorizationService",
]
