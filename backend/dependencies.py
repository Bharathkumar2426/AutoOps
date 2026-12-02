"""dependencies.py - FastAPI Dependency Providers for AutoOps Backend.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphases 9.1 & 9.2)
"""

import time
from typing import Generator
from fastapi import Depends, Request
from sqlalchemy.orm import Session

from .config import BackendSettings, get_settings
from .db.engine import DatabaseManager, get_db_manager
from .db.services import EngineeringPersistenceService

# Module start time used for uptime tracking
_SERVER_START_TIME: float = time.time()


def get_start_time() -> float:
    """Returns the server start timestamp."""
    return _SERVER_START_TIME


def set_start_time(timestamp: float) -> None:
    """Sets the server start timestamp (primarily used in testing or app init)."""
    global _SERVER_START_TIME
    _SERVER_START_TIME = timestamp


def get_uptime_seconds() -> float:
    """Calculates server uptime in seconds."""
    return max(0.0, time.time() - _SERVER_START_TIME)


def get_app_settings() -> BackendSettings:
    """FastAPI dependency to retrieve application configuration."""
    return get_settings()


def get_db(request: Request) -> Generator[Session, None, None]:
    """
    FastAPI dependency providing a scoped SQLAlchemy Session.
    Ensures rollback on error and guaranteed session closure after request completion.
    """
    db_manager: DatabaseManager = getattr(request.app.state, "db_manager", None) or get_db_manager()
    session = db_manager.create_session()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_persistence_service(
    db: Session = Depends(get_db),
) -> EngineeringPersistenceService:
    """FastAPI dependency providing an EngineeringPersistenceService bound to the request session."""
    return EngineeringPersistenceService(db)
