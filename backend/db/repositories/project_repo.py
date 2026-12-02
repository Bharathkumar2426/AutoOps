"""project_repo.py - Project Repository.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import List, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models.project import Project
from .base import BaseRepository


class ProjectRepository(BaseRepository[Project]):
    """Persistence operations for Project entities."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Project)

    def create(
        self,
        name: str,
        owner_user_id: str,
        description: Optional[str] = None,
        repository_url: Optional[str] = None,
        status: str = "active",
    ) -> Project:
        project = Project(
            name=name,
            owner_user_id=owner_user_id,
            description=description,
            repository_url=repository_url,
            status=status,
        )
        return self.add(project)

    def list_by_owner(self, owner_user_id: str, limit: int = 100, offset: int = 0) -> List[Project]:
        stmt = (
            select(Project)
            .where(Project.owner_user_id == owner_user_id)
            .order_by(Project.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def get_by_owner_and_name(self, owner_user_id: str, name: str) -> Optional[Project]:
        stmt = select(Project).where(
            Project.owner_user_id == owner_user_id,
            Project.name == name.strip(),
        )
        return self.session.scalars(stmt).first()

    def update_status(self, project_id: str, status: str) -> Project:
        project = self.get_or_raise(project_id)
        project.status = status
        self.flush()
        return project
