"""exceptions.py - Security, Authentication, and Authorization Exceptions.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""


class SecurityError(Exception):
    """Base exception for authentication and authorization errors."""


class PasswordPolicyError(SecurityError):
    """Raised when a password fails strength/policy validation."""


class AuthenticationError(SecurityError):
    """Raised when credentials or session tokens are invalid, expired, or revoked."""


class TokenValidationError(AuthenticationError):
    """Raised when a JWT or refresh token fails signature, expiry, or claim checks."""


class AuthorizationError(SecurityError):
    """Raised when an authenticated user lacks required permissions or project access."""
