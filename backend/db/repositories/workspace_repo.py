"""workspace_repo.py - Workspace Repository.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import Any, Dict, List, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models.workspace import Workspace
from .base import BaseRepository


class WorkspaceRepository(BaseRepository[Workspace]):
    """Persistence operations for Workspace entities."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Workspace)

    def create(
        self,
        project_id: str,
        name: str,
        description: Optional[str] = None,
        configuration: Optional[Dict[str, Any]] = None,
    ) -> Workspace:
        workspace = Workspace(
            project_id=project_id,
            name=name,
            description=description,
            configuration=configuration if configuration is not None else {},
        )
        return self.add(workspace)

    def list_by_project(self, project_id: str, limit: int = 100, offset: int = 0) -> List[Workspace]:
        stmt = (
            select(Workspace)
            .where(Workspace.project_id == project_id)
            .order_by(Workspace.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def get_by_project_and_name(self, project_id: str, name: str) -> Optional[Workspace]:
        stmt = select(Workspace).where(
            Workspace.project_id == project_id,
            Workspace.name == name.strip(),
        )
        return self.session.scalars(stmt).first()

    def update_configuration(self, workspace_id: str, configuration: Dict[str, Any]) -> Workspace:
        workspace = self.get_or_raise(workspace_id)
        workspace.configuration = configuration
        self.flush()
        return workspace
