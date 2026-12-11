"""tokens.py - JWT Access Token & Refresh Token Security Utilities.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""

from datetime import datetime, timedelta, timezone
import hashlib
import secrets
import threading
import time
from typing import Any, Dict, Optional
import uuid

from jose import JWTError, jwt

from ..config import BackendSettings
from .exceptions import TokenValidationError

_ALLOWED_ALGORITHMS = {"HS256", "HS384", "HS512"}

# Thread-safe in-process revocation store for short-lived access token JTIs.
# Note: in multi-process deployments, share this via a central store; single-process
# revocation ensures immediate logout invalidation for the active instance.
_REVOKED_JTI_LOCK = threading.Lock()
_REVOKED_JTIS: Dict[str, float] = {}


def revoke_access_token(jti: str, exp_timestamp: Optional[float] = None) -> None:
    """Marks an access token JTI as revoked until its natural expiry."""
    if not jti:
        return
    now = time.time()
    expiry = float(exp_timestamp) if exp_timestamp is not None else now + 3600.0
    with _REVOKED_JTI_LOCK:
        expired = [k for k, v in _REVOKED_JTIS.items() if v <= now]
        for k in expired:
            del _REVOKED_JTIS[k]
        _REVOKED_JTIS[jti] = expiry


def is_access_token_revoked(jti: Optional[str]) -> bool:
    """Checks whether an access token JTI has been revoked."""
    if not jti:
        return False
    now = time.time()
    with _REVOKED_JTI_LOCK:
        exp = _REVOKED_JTIS.get(jti)
        if exp is None:
            return False
        if exp <= now:
            del _REVOKED_JTIS[jti]
            return False
        return True


def clear_revoked_access_tokens() -> None:
    """Clears the in-memory access token revocation store (for tests)."""
    with _REVOKED_JTI_LOCK:
        _REVOKED_JTIS.clear()


def create_access_token(
    user_id: str,
    role: str,
    settings: BackendSettings,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """
    Issues a signed JWT access token with strict algorithm, issuer, type, and expiry claims.
    """
    algorithm = settings.jwt_algorithm.upper()
    if algorithm not in _ALLOWED_ALGORITHMS:
        raise TokenValidationError(f"Unsupported JWT signing algorithm '{algorithm}'.")

    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(minutes=settings.jwt_access_token_expire_minutes))

    payload: Dict[str, Any] = {
        "sub": user_id,
        "role": role,
        "type": "access",
        "iss": settings.jwt_issuer,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
        "jti": str(uuid.uuid4()),
    }
    secret = settings.get_effective_jwt_secret()
    return jwt.encode(payload, secret, algorithm=algorithm)


def decode_access_token(token: str, settings: BackendSettings) -> Dict[str, Any]:
    """
    Validates a JWT access token: verifies signature, algorithm, issuer, expiry,
    presence of 'sub', and token type == 'access'. Rejects unsigned or tampered tokens.
    """
    if not token or not isinstance(token, str):
        raise TokenValidationError("Missing or malformed bearer token.")

    algorithm = settings.jwt_algorithm.upper()
    if algorithm not in _ALLOWED_ALGORITHMS:
        raise TokenValidationError("Invalid server JWT algorithm configuration.")

    # Reject 'none' or mismatched header algorithms before decoding
    try:
        header = jwt.get_unverified_header(token)
    except JWTError as exc:
        raise TokenValidationError("Invalid token header.") from exc

    header_alg = str(header.get("alg", "")).upper()
    if not header_alg or header_alg == "NONE" or header_alg != algorithm:
        raise TokenValidationError("Unsupported or mismatched token algorithm.")

    secret = settings.get_effective_jwt_secret()
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[algorithm],
            issuer=settings.jwt_issuer,
            options={
                "require_exp": True,
                "require_sub": True,
                "verify_signature": True,
                "verify_exp": True,
                "verify_iss": True,
            },
        )
    except JWTError as exc:
        raise TokenValidationError("Invalid or expired authentication token.") from exc

    if payload.get("type") != "access" or not payload.get("sub"):
        raise TokenValidationError("Invalid token claims.")

    if is_access_token_revoked(payload.get("jti")):
        raise TokenValidationError("Authentication token has been revoked.")

    return payload


def generate_refresh_token() -> str:
    """Generates a cryptographically random opaque refresh token."""
    return secrets.token_urlsafe(48)


def hash_refresh_token(raw_token: str) -> str:
    """Returns a SHA-256 hex digest of a raw refresh token for secure DB storage."""
    if not raw_token or not isinstance(raw_token, str):
        raise TokenValidationError("Refresh token must be a non-empty string.")
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
