"""dependencies.py - FastAPI Authentication & Authorization Dependencies.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""

from typing import Callable
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from ..config import BackendSettings
from ..db.models import User
from ..db.repositories import UserRepository
from ..db.services.auth_service import AuthService, AuthorizationService
from ..dependencies import get_app_settings, get_db
from .exceptions import AuthenticationError, AuthorizationError, TokenValidationError
from .rbac import Permission, PlatformRole
from .tokens import decode_access_token

_bearer_scheme = HTTPBearer(auto_error=False)


def get_auth_service(
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> AuthService:
    """FastAPI dependency returning an AuthService bound to the request session."""
    return AuthService(db, settings)


def get_authorization_service(
    db: Session = Depends(get_db),
) -> AuthorizationService:
    """FastAPI dependency returning an AuthorizationService bound to the request session."""
    return AuthorizationService(db)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
) -> User:
    """
    Validates the Bearer JWT access token and returns the active User.
    Raises HTTP 401 on missing, tampered, expired, or inactive credentials.
    """
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(credentials.credentials, settings)
    except (TokenValidationError, AuthenticationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user_id = str(payload.get("sub", ""))
    user = UserRepository(db).get_by_id(user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_platform_roles(*roles: PlatformRole) -> Callable[[User], User]:
    """Dependency factory enforcing one of the allowed platform roles."""
    allowed = {role.value for role in roles}

    def _dependency(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions to perform this action.",
            )
        return current_user

    return _dependency


def require_platform_permission(permission: Permission) -> Callable[[User], User]:
    """Dependency factory enforcing a specific platform-level Permission."""

    def _dependency(current_user: User = Depends(get_current_user)) -> User:
        try:
            AuthorizationService.require_platform_permission(current_user, permission)
        except AuthorizationError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc
        return current_user

    return _dependency
