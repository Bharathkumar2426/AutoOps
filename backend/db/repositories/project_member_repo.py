"""project_member_repo.py - ProjectMember Repository.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""

from typing import List, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models.project_member import ProjectMember
from .base import BaseRepository


class ProjectMemberRepository(BaseRepository[ProjectMember]):
    """Persistence operations for ProjectMember access-control records."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, ProjectMember)

    def add_member(self, project_id: str, user_id: str, role: str = "developer") -> ProjectMember:
        member = ProjectMember(project_id=project_id, user_id=user_id, role=role)
        return self.add(member)

    def get_membership(self, project_id: str, user_id: str) -> Optional[ProjectMember]:
        stmt = select(ProjectMember).where(
            ProjectMember.project_id == project_id,
            ProjectMember.user_id == user_id,
        )
        return self.session.scalars(stmt).first()

    def list_by_project(self, project_id: str, limit: int = 100, offset: int = 0) -> List[ProjectMember]:
        stmt = (
            select(ProjectMember)
            .where(ProjectMember.project_id == project_id)
            .order_by(ProjectMember.created_at.asc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def list_by_user(self, user_id: str, limit: int = 100, offset: int = 0) -> List[ProjectMember]:
        stmt = (
            select(ProjectMember)
            .where(ProjectMember.user_id == user_id)
            .order_by(ProjectMember.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def update_role(self, project_id: str, user_id: str, role: str) -> Optional[ProjectMember]:
        member = self.get_membership(project_id, user_id)
        if member is None:
            return None
        member.role = role
        self.flush()
        return member
