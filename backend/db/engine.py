"""engine.py - SQLAlchemy Engine & Session Lifecycle Management.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)

Provides:
- create_db_engine: Dialect-aware SQLAlchemy engine factory (SQLite & PostgreSQL).
- DatabaseManager: Encapsulates engine, sessionmaker, explicit schema init, and cleanup.
- get_db_manager / reset_db_manager: Centralized singleton lifecycle helpers.
"""

from contextlib import contextmanager
import logging
from typing import Any, Dict, Generator, Optional

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from ..config import BackendSettings, get_settings, mask_database_url
from .base import Base

logger = logging.getLogger(__name__)


def _is_sqlite_url(database_url: str) -> bool:
    return database_url.strip().lower().startswith("sqlite")


def _configure_sqlite_pragmas(engine: Engine) -> None:
    """Enforces SQLite foreign key constraints on every new connection."""

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def create_db_engine(
    database_url: str,
    echo: bool = False,
    pool_size: int = 5,
    max_overflow: int = 10,
    pool_timeout: int = 30,
    pool_recycle: int = 1800,
) -> Engine:
    """
    Creates a configured SQLAlchemy Engine supporting SQLite (dev/test) and PostgreSQL (prod).
    """
    if not database_url or not database_url.strip():
        raise ValueError("database_url must be a non-empty connection string.")

    masked = mask_database_url(database_url)
    logger.debug("Initializing SQLAlchemy engine for target: %s", masked)

    if _is_sqlite_url(database_url):
        connect_args = {"check_same_thread": False}
        is_memory = ":memory:" in database_url or database_url.rstrip("/") == "sqlite://"
        engine_kwargs: Dict[str, Any] = {
            "echo": echo,
            "connect_args": connect_args,
            "future": True,
        }
        if is_memory:
            engine_kwargs["poolclass"] = StaticPool

        engine = create_engine(database_url, **engine_kwargs)
        _configure_sqlite_pragmas(engine)
        return engine

    # PostgreSQL and other pooled RDBMS backends
    return create_engine(
        database_url,
        echo=echo,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=pool_timeout,
        pool_recycle=pool_recycle,
        pool_pre_ping=True,
        future=True,
    )


class DatabaseManager:
    """
    Manages the SQLAlchemy Engine and SessionLocal factory lifecycle.

    Note: Does NOT auto-create tables on instantiation so production deployments
    remain controlled by explicit Alembic migrations or explicit `init_db()` calls.
    """

    def __init__(
        self,
        database_url: str,
        echo: bool = False,
        pool_size: int = 5,
        max_overflow: int = 10,
        pool_timeout: int = 30,
        pool_recycle: int = 1800,
    ) -> None:
        self.database_url = database_url
        self.engine: Engine = create_db_engine(
            database_url=database_url,
            echo=echo,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_timeout=pool_timeout,
            pool_recycle=pool_recycle,
        )
        self.session_factory = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

    @property
    def dialect_name(self) -> str:
        """Returns the database dialect (e.g., 'sqlite', 'postgresql') without credentials."""
        return self.engine.dialect.name

    def init_db(self) -> None:
        """
        Explicitly creates all registered ORM tables.
        Intended for local development setup, CLI initialization, and isolated tests.
        """
        # Import models to guarantee metadata registration
        from . import models  # noqa: F401

        Base.metadata.create_all(bind=self.engine)

    def drop_all(self) -> None:
        """Explicitly drops all registered ORM tables (for isolated test teardown)."""
        from . import models  # noqa: F401

        Base.metadata.drop_all(bind=self.engine)

    def create_session(self) -> Session:
        """Creates a new SQLAlchemy Session."""
        return self.session_factory()

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """
        Provides a transactional session scope with automatic commit/rollback and close.
        """
        session = self.create_session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def check_connection(self) -> bool:
        """Executes a lightweight connectivity check."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            logger.warning("Database connectivity check failed: %s", type(exc).__name__)
            return False

    def dispose(self) -> None:
        """Disposes the underlying engine connection pool."""
        self.engine.dispose()


_DEFAULT_DB_MANAGER: Optional[DatabaseManager] = None


def get_db_manager(settings: Optional[BackendSettings] = None) -> DatabaseManager:
    """
    Returns the singleton DatabaseManager configured from BackendSettings.
    """
    global _DEFAULT_DB_MANAGER
    if _DEFAULT_DB_MANAGER is None:
        cfg = settings or get_settings()
        _DEFAULT_DB_MANAGER = DatabaseManager(
            database_url=cfg.database_url,
            echo=cfg.database_echo,
            pool_size=cfg.database_pool_size,
            max_overflow=cfg.database_max_overflow,
        )
    return _DEFAULT_DB_MANAGER


def reset_db_manager() -> None:
    """Disposes and clears the cached singleton DatabaseManager (primarily for testing)."""
    global _DEFAULT_DB_MANAGER
    if _DEFAULT_DB_MANAGER is not None:
        _DEFAULT_DB_MANAGER.dispose()
        _DEFAULT_DB_MANAGER = None
