"""logging.py - Structured Application Logging and Secret Protection.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)

Provides:
- setup_logging: Initializes formatted structured logging with level management.
- SanitizingFormatter: Custom logging formatter that automatically masks secrets and tokens.
"""

from contextvars import ContextVar, Token
import logging
import re
import sys
from typing import Optional

request_id_var: ContextVar[str] = ContextVar("autoops_request_id", default="-")


def set_request_id(request_id: str) -> Token:
    return request_id_var.set(request_id)


def reset_request_id(token: Token) -> None:
    request_id_var.reset(token)

# Try to reuse Phase 8 secret redactor, fallback to inline pattern matching
try:
    from agents.safety.redaction import redact_secrets
except ImportError:
    SECRET_REGEX = re.compile(
        r'(?i)(api[_-]?key|token|secret|password|bearer)\s*[:=]\s*["\']?([a-zA-Z0-9_\-\.]{8,})["\']?'
    )

    def redact_secrets(text: str) -> str:
        return SECRET_REGEX.sub(r'\1="[REDACTED_SECRET]"', str(text))


_DB_URL_CREDENTIAL_REGEX = re.compile(
    r'((?:postgres(?:ql)?|mysql|mariadb|mssql|oracle)(?:\+[a-z0-9_]+)?://[^:\s/]+:)([^@\s]+)(@)'
)
_JWT_REGEX = re.compile(r'\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b')
_TOKEN_PREFIX_REGEX = re.compile(
    r'\b(?:github_pat_[A-Za-z0-9_]{10,}|gh[pousr]_[A-Za-z0-9_]{10,}|sk-[A-Za-z0-9_-]{12,}|AIza[A-Za-z0-9_-]{12,})\b'
)


class _RequestContextFilter(logging.Filter):
    """Injects correlation request_id from contextvars into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_var.get()
        return True


class SanitizingFormatter(logging.Formatter):
    """
    Logging formatter that guarantees all log records are sanitized
    against sensitive tokens, API keys, passwords, database credentials,
    JWTs, GitHub PATs, and authorization headers.
    """

    def format(self, record: logging.LogRecord) -> str:
        original = super().format(record)
        sanitized = redact_secrets(original)
        sanitized = _DB_URL_CREDENTIAL_REGEX.sub(r'\1[REDACTED]\3', sanitized)
        sanitized = _JWT_REGEX.sub('[REDACTED_JWT]', sanitized)
        return _TOKEN_PREFIX_REGEX.sub('[REDACTED_TOKEN]', sanitized)


def setup_logging(log_level: str = "INFO") -> None:
    """
    Configures root logging with the SanitizingFormatter and target level.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Replace existing handlers to ensure single sanitized stream
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    formatter = SanitizingFormatter(
        fmt="%(asctime)s [%(levelname)s] [%(name)s] [req=%(request_id)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.addFilter(_RequestContextFilter())
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Silence noisy third-party loggers
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.error").setLevel(logging.INFO)
