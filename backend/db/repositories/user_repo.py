"""user_repo.py - User Repository.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from typing import List, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models.user import User
from .base import BaseRepository


class UserRepository(BaseRepository[User]):
    """Persistence operations for User entities."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, User)

    def create(self, email: str, display_name: str, is_active: bool = True) -> User:
        user = User(email=email, display_name=display_name, is_active=is_active)
        return self.add(user)

    def get_by_email(self, email: str) -> Optional[User]:
        stmt = select(User).where(User.email == email.strip().lower())
        return self.session.scalars(stmt).first()

    def list_active(self, limit: int = 100, offset: int = 0) -> List[User]:
        stmt = select(User).where(User.is_active.is_(True)).offset(offset).limit(limit)
        return list(self.session.scalars(stmt).all())

    def update_profile(
        self,
        user_id: str,
        display_name: Optional[str] = None,
        is_active: Optional[bool] = None,
    ) -> User:
        user = self.get_or_raise(user_id)
        if display_name is not None:
            user.display_name = display_name
        if is_active is not None:
            user.is_active = is_active
        self.flush()
        return user
