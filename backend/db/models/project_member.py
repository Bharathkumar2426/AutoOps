"""project_member.py - ProjectMember ORM Model.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""

from sqlalchemy import ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from ..base import Base, TimestampMixin, generate_uuid
from ..exceptions import PersistenceValidationError

_VALID_PROJECT_ROLES = {"project_owner", "developer", "viewer"}


class ProjectMember(Base, TimestampMixin):
    """Associates a user with a project and a project-specific role."""

    __tablename__ = "project_members"
    __table_args__ = (
        UniqueConstraint("project_id", "user_id", name="uq_project_members_project_user"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(50), default="developer", nullable=False, index=True)

    # Relationships
    project: Mapped["Project"] = relationship("Project", back_populates="members")
    user: Mapped["User"] = relationship("User", back_populates="project_memberships")

    @validates("project_id", "user_id")
    def _validate_ids(self, key: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PersistenceValidationError(f"ProjectMember.{key} must be a non-empty string.")
        return value.strip()

    @validates("role")
    def _validate_role(self, _key: str, value: str) -> str:
        if not isinstance(value, str) or value.strip().lower() not in _VALID_PROJECT_ROLES:
            raise PersistenceValidationError(
                f"Invalid ProjectMember.role '{value}'. Allowed: {sorted(_VALID_PROJECT_ROLES)}"
            )
        return value.strip().lower()
