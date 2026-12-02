"""task_repo.py - EngineeringTask Repository.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import List, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models.task import EngineeringTask
from .base import BaseRepository


class TaskRepository(BaseRepository[EngineeringTask]):
    """Persistence operations for EngineeringTask entities."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, EngineeringTask)

    def create(
        self,
        project_id: str,
        title: str,
        task_type: str,
        workspace_id: Optional[str] = None,
        description: Optional[str] = None,
        priority: str = "medium",
        status: str = "pending",
    ) -> EngineeringTask:
        task = EngineeringTask(
            project_id=project_id,
            workspace_id=workspace_id,
            title=title,
            description=description,
            task_type=task_type,
            priority=priority,
            status=status,
        )
        return self.add(task)

    def list_by_project(
        self,
        project_id: str,
        status: Optional[str] = None,
        task_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[EngineeringTask]:
        stmt = select(EngineeringTask).where(EngineeringTask.project_id == project_id)
        if status is not None:
            stmt = stmt.where(EngineeringTask.status == status)
        if task_type is not None:
            stmt = stmt.where(EngineeringTask.task_type == task_type)
        stmt = stmt.order_by(EngineeringTask.created_at.desc()).offset(offset).limit(limit)
        return list(self.session.scalars(stmt).all())

    def list_by_workspace(self, workspace_id: str, limit: int = 100, offset: int = 0) -> List[EngineeringTask]:
        stmt = (
            select(EngineeringTask)
            .where(EngineeringTask.workspace_id == workspace_id)
            .order_by(EngineeringTask.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def update_status(self, task_id: str, status: str) -> EngineeringTask:
        task = self.get_or_raise(task_id)
        task.status = status
        self.flush()
        return task
