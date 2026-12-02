"""refresh_token_repo.py - RefreshToken Repository.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""

from datetime import datetime
from typing import Optional
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ..base import generate_uuid, utc_now
from ..models.refresh_token import RefreshToken
from .base import BaseRepository


class RefreshTokenRepository(BaseRepository[RefreshToken]):
    """Persistence operations for hashed RefreshToken records."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, RefreshToken)

    def create(
        self,
        user_id: str,
        token_hash: str,
        expires_at: datetime,
        family_id: Optional[str] = None,
    ) -> RefreshToken:
        record = RefreshToken(
            user_id=user_id,
            token_hash=token_hash,
            family_id=family_id or generate_uuid(),
            expires_at=expires_at,
        )
        return self.add(record)

    def get_by_hash(self, token_hash: str) -> Optional[RefreshToken]:
        stmt = select(RefreshToken).where(RefreshToken.token_hash == token_hash)
        return self.session.scalars(stmt).first()

    def revoke_token(
        self,
        token_id: str,
        replaced_by_token_id: Optional[str] = None,
    ) -> None:
        now = utc_now()
        stmt = (
            update(RefreshToken)
            .where(RefreshToken.id == token_id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=now, replaced_by_token_id=replaced_by_token_id)
        )
        self.session.execute(stmt)
        self.flush()

    def revoke_family(self, family_id: str) -> int:
        """Revokes all active refresh tokens in a rotation family (used on reuse detection)."""
        now = utc_now()
        stmt = (
            update(RefreshToken)
            .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        result = self.session.execute(stmt)
        self.flush()
        return int(result.rowcount or 0)

    def revoke_all_for_user(self, user_id: str) -> int:
        now = utc_now()
        stmt = (
            update(RefreshToken)
            .where(RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        result = self.session.execute(stmt)
        self.flush()
        return int(result.rowcount or 0)
