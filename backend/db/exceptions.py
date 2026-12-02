"""exceptions.py - Database & Persistence Layer Exceptions.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""


class DatabaseError(Exception):
    """Base exception for all database and persistence layer errors."""


class EntityNotFoundError(DatabaseError):
    """Raised when a requested record does not exist."""


class DuplicateEntityError(DatabaseError):
    """Raised when a uniqueness constraint would be violated."""


class IntegrityViolationError(DatabaseError):
    """Raised when a foreign key or relational integrity constraint fails."""


class CrossProjectBoundaryError(IntegrityViolationError):
    """Raised when an operation attempts to link entities across different projects."""


class PersistenceValidationError(DatabaseError):
    """Raised when required fields or domain constraints are invalid."""
