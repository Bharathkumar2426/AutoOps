"""passwords.py - Argon2id Password Hashing and Strength Validation.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""

import re
from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from .exceptions import PasswordPolicyError

_MIN_PASSWORD_LENGTH = 10
_MAX_PASSWORD_LENGTH = 128

# Explicit Argon2id configuration (OWASP recommended parameters)
_ARGON2_HASHER = PasswordHasher(
    time_cost=2,
    memory_cost=65536,  # 64 MiB
    parallelism=2,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)

# Precomputed dummy hash used to mitigate user-enumeration timing attacks
_DUMMY_HASH = _ARGON2_HASHER.hash("DummyTimingMitigation!2026#AutoOps")


def validate_password_strength(password: str) -> None:
    """
    Validates password complexity requirements:
    - 10 to 128 characters
    - At least one uppercase letter, lowercase letter, digit, and special character
    - Not purely whitespace
    """
    if not isinstance(password, str) or not password.strip():
        raise PasswordPolicyError("Password must be a non-empty string.")
    if len(password) < _MIN_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"Password must be at least {_MIN_PASSWORD_LENGTH} characters long."
        )
    if len(password) > _MAX_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"Password must not exceed {_MAX_PASSWORD_LENGTH} characters."
        )
    if not re.search(r"[A-Z]", password):
        raise PasswordPolicyError("Password must contain at least one uppercase letter.")
    if not re.search(r"[a-z]", password):
        raise PasswordPolicyError("Password must contain at least one lowercase letter.")
    if not re.search(r"\d", password):
        raise PasswordPolicyError("Password must contain at least one digit.")
    if not re.search(r"[^A-Za-z0-9\s]", password):
        raise PasswordPolicyError("Password must contain at least one special character.")


def hash_password(password: str) -> str:
    """Validates password strength and returns an Argon2id hash."""
    validate_password_strength(password)
    return _ARGON2_HASHER.hash(password)


def verify_password(password: str, password_hash: str | None) -> bool:
    """
    Verifies a plaintext password against an Argon2id hash in constant time.
    Runs a dummy verification if password_hash is None to reduce timing side-channels.
    """
    if not password or not isinstance(password, str):
        return False
    if not password_hash or not isinstance(password_hash, str):
        try:
            _ARGON2_HASHER.verify(_DUMMY_HASH, password)
        except Exception:
            pass
        return False
    try:
        return bool(_ARGON2_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_rehash(password_hash: str) -> bool:
    """Returns True if the stored Argon2id hash parameters are outdated."""
    try:
        return _ARGON2_HASHER.check_needs_rehash(password_hash)
    except Exception:
        return False
