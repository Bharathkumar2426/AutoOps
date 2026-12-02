"""user.py - User ORM Model.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphases 9.2 & 9.3)
"""

from datetime import datetime
from typing import List, Optional
from sqlalchemy import Boolean, DateTime, String
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from ..base import Base, TimestampMixin, generate_uuid
from ..exceptions import PersistenceValidationError

_VALID_PLATFORM_ROLES = {"admin", "project_owner", "developer", "viewer"}


class User(Base, TimestampMixin):
    """Represents a platform user with role-based access and password hash storage."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    password_hash: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    role: Mapped[str] = mapped_column(String(50), default="developer", nullable=False, index=True)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships
    projects: Mapped[List["Project"]] = relationship(
        "Project",
        back_populates="owner",
        cascade="all, delete-orphan",
    )
    project_memberships: Mapped[List["ProjectMember"]] = relationship(
        "ProjectMember",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    refresh_tokens: Mapped[List["RefreshToken"]] = relationship(
        "RefreshToken",
        back_populates="user",
        cascade="all, delete-orphan",
    )

    @validates("email", "display_name")
    def _validate_non_empty(self, key: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PersistenceValidationError(f"User.{key} must be a non-empty string.")
        cleaned = value.strip()
        if key == "email":
            if "@" not in cleaned or "." not in cleaned.split("@")[-1]:
                raise PersistenceValidationError(f"User.email is not a valid email format: '{cleaned}'.")
            return cleaned.lower()
        return cleaned

    @validates("role")
    def _validate_role(self, _key: str, value: str) -> str:
        if not isinstance(value, str) or value.strip().lower() not in _VALID_PLATFORM_ROLES:
            raise PersistenceValidationError(
                f"Invalid User.role '{value}'. Allowed: {sorted(_VALID_PLATFORM_ROLES)}"
            )
        return value.strip().lower()
