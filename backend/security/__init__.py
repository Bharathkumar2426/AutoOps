"""security/__init__.py - Security & Authorization Package Exports."""

from .exceptions import (
    AuthenticationError,
    AuthorizationError,
    PasswordPolicyError,
    SecurityError,
    TokenValidationError,
)
from .passwords import hash_password, needs_rehash, validate_password_strength, verify_password
from .rbac import (
    PLATFORM_ROLE_PERMISSIONS,
    PROJECT_ROLE_PERMISSIONS,
    Permission,
    PlatformRole,
    ProjectRole,
    has_platform_permission,
    has_project_permission,
)
from .tokens import (
    create_access_token,
    decode_access_token,
    generate_refresh_token,
    hash_refresh_token,
)

__all__ = [
    "SecurityError",
    "PasswordPolicyError",
    "AuthenticationError",
    "TokenValidationError",
    "AuthorizationError",
    "validate_password_strength",
    "hash_password",
    "verify_password",
    "needs_rehash",
    "create_access_token",
    "decode_access_token",
    "generate_refresh_token",
    "hash_refresh_token",
    "PlatformRole",
    "ProjectRole",
    "Permission",
    "PLATFORM_ROLE_PERMISSIONS",
    "PROJECT_ROLE_PERMISSIONS",
    "has_platform_permission",
    "has_project_permission",
]
