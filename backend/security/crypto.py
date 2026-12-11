"""crypto.py - Authenticated Symmetric Encryption for External Credentials.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.1)

Uses cryptography.fernet.Fernet (AES-128-CBC + HMAC-SHA256) so GitHub access
tokens are never stored in plaintext in the database.
"""

import base64
import hashlib
from cryptography.fernet import Fernet, InvalidToken

from ..config import BackendSettings, EnvironmentType


def _derive_fernet_key(settings: BackendSettings) -> bytes:
    """Derives a 32-byte URL-safe base64 Fernet key from configured secrets."""
    raw = settings.encryption_key
    if raw and len(raw.strip()) >= 16:
        digest = hashlib.sha256(raw.strip().encode("utf-8")).digest()
        return base64.urlsafe_b64encode(digest)

    if settings.environment == EnvironmentType.PRODUCTION:
        raise RuntimeError(
            "AUTOOPS_ENCRYPTION_KEY must be configured (>= 16 chars) in production "
            "to encrypt external integration credentials at rest."
        )

    # In dev/test, derive deterministically from the effective JWT secret
    fallback = settings.get_effective_jwt_secret()
    digest = hashlib.sha256(f"autoops-enc:{fallback}".encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest)


def encrypt_secret(plaintext: str, settings: BackendSettings) -> str:
    """Encrypts a sensitive credential string for database storage."""
    if not plaintext or not isinstance(plaintext, str):
        raise ValueError("Secret to encrypt must be a non-empty string.")
    fernet = Fernet(_derive_fernet_key(settings))
    return fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt_secret(ciphertext: str, settings: BackendSettings) -> str:
    """Decrypts an encrypted credential string."""
    if not ciphertext or not isinstance(ciphertext, str):
        raise ValueError("Encrypted secret must be a non-empty string.")
    fernet = Fernet(_derive_fernet_key(settings))
    try:
        return fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("Failed to decrypt stored credential (invalid key or corrupted ciphertext).") from exc


def mask_token_hint(raw_token: str) -> str:
    """Returns a non-sensitive display hint (e.g. 'ghp_...a1b2') without exposing the secret."""
    cleaned = (raw_token or "").strip()
    if len(cleaned) <= 8:
        return "****"
    return f"{cleaned[:4]}...{cleaned[-4:]}"
