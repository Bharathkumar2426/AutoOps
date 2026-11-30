"""redaction.py - Secret and Credential Redaction for AutoOps Agents.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.4)

Provides:
- redact_secrets: Sanitizes text by masking API keys, credentials, tokens, and passwords.
- contains_secrets: Checks if text likely contains unmasked secrets or sensitive patterns.
"""

from typing import List, Tuple
import re

# Regex patterns matching common secrets and credentials
SECRET_PATTERNS: List[Tuple[str, str]] = [
    # Explicit key-value pairs (API_KEY = "...", password = "...")
    (
        r'(?i)(api[_-]?key|token|secret|password|access[_-]?key|auth[_-]?token|private[_-]?key)\s*[:=]\s*["\']([a-zA-Z0-9_\-\.]{8,})["\']',
        r'\1="[REDACTED_SECRET]"',
    ),
    # Common provider prefixes: Google API key (AIza...), OpenAI (sk-...), GitHub (ghp_...)
    (r'\bAIza[0-9A-Za-z-_]{35}\b', '[REDACTED_GOOGLE_API_KEY]'),
    (r'\bsk-[a-zA-Z0-9]{20,}\b', '[REDACTED_OPENAI_API_KEY]'),
    (r'\bghp_[a-zA-Z0-9]{36}\b', '[REDACTED_GITHUB_TOKEN]'),
    (r'\bBearer\s+[a-zA-Z0-9_\-\.]{16,}\b', 'Bearer [REDACTED_BEARER_TOKEN]'),
    # PEM Private Keys
    (
        r'-----BEGIN\s+(?:RSA\s+)?PRIVATE\s+KEY-----[\s\S]+?-----END\s+(?:RSA\s+)?PRIVATE\s+KEY-----',
        '[REDACTED_PRIVATE_KEY]',
    ),
]


def redact_secrets(text: str) -> str:
    """
    Scans text and replaces any detected secrets, API keys, passwords,
    or credential patterns with standardized redaction markers.
    """
    if not text or not isinstance(text, str):
        return text

    sanitized = text
    for pattern, replacement in SECRET_PATTERNS:
        sanitized = re.sub(pattern, replacement, sanitized)
    return sanitized


def contains_secrets(text: str) -> bool:
    """
    Returns True if the text contains any identifiable secret or credential pattern.
    """
    if not text or not isinstance(text, str):
        return False

    for pattern, _ in SECRET_PATTERNS:
        if re.search(pattern, text):
            return True
    return False
