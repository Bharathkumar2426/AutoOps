"""base.py - Generic Base Repository for SQLAlchemy ORM Models.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import Generic, List, Optional, Type, TypeVar
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..base import Base
from ..exceptions import (
    DuplicateEntityError,
    EntityNotFoundError,
    IntegrityViolationError,
)

ModelT = TypeVar("ModelT", bound=Base)


class BaseRepository(Generic[ModelT]):
    """Generic repository providing reusable CRUD and flush/error-translation helpers."""

    model: Type[ModelT]

    def __init__(self, session: Session, model: Type[ModelT]) -> None:
        self.session = session
        self.model = model

    def get_by_id(self, entity_id: str) -> Optional[ModelT]:
        """Fetches an entity by primary key ID, or returns None."""
        return self.session.get(self.model, entity_id)

    def get_or_raise(self, entity_id: str) -> ModelT:
        """Fetches an entity by primary key ID, raising EntityNotFoundError if absent."""
        instance = self.get_by_id(entity_id)
        if instance is None:
            raise EntityNotFoundError(f"{self.model.__name__} '{entity_id}' not found.")
        return instance

    def list_all(self, limit: int = 100, offset: int = 0) -> List[ModelT]:
        """Lists entities with pagination."""
        stmt = select(self.model).offset(offset).limit(limit)
        return list(self.session.scalars(stmt).all())

    def add(self, instance: ModelT) -> ModelT:
        """Adds an instance and flushes to surface integrity/validation errors early."""
        self.session.add(instance)
        self.flush()
        return instance

    def delete(self, instance: ModelT) -> None:
        """Deletes an instance and flushes."""
        self.session.delete(instance)
        self.flush()

    def flush(self) -> None:
        """Flushes pending session changes, translating DB integrity errors cleanly."""
        try:
            self.session.flush()
        except IntegrityError as exc:
            msg = str(exc.orig).lower() if exc.orig else str(exc).lower()
            if "unique" in msg or "duplicate" in msg:
                raise DuplicateEntityError(
                    f"Duplicate {self.model.__name__} violates uniqueness constraint."
                ) from exc
            raise IntegrityViolationError(
                f"Integrity constraint violation on {self.model.__name__}."
            ) from exc
