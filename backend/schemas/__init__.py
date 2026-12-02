"""__init__.py - Backend Pydantic Schemas Package.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)
"""

from .common import (
    HealthResponse,
    VersionedHealthResponse,
    ErrorDetail,
    ErrorResponse,
)
from .status import (
    SubsystemStatus,
    BackendStatusResponse,
)
from .auth import (
    LoginRequest,
    LogoutRequest,
    LogoutResponse,
    ProjectMemberAssignRequest,
    ProjectMemberResponse,
    RefreshTokenRequest,
    RegisterRequest,
    TokenPairResponse,
    UserResponse,
)

__all__ = [
    "HealthResponse",
    "VersionedHealthResponse",
    "ErrorDetail",
    "ErrorResponse",
    "SubsystemStatus",
    "BackendStatusResponse",
    "RegisterRequest",
    "LoginRequest",
    "RefreshTokenRequest",
    "LogoutRequest",
    "UserResponse",
    "TokenPairResponse",
    "LogoutResponse",
    "ProjectMemberAssignRequest",
    "ProjectMemberResponse",
]
