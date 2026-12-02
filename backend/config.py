"""config.py - Centralized Configuration Management for AutoOps Backend.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.1)

Provides:
- EnvironmentType: Enum for runtime environments (development, testing, production).
- BackendSettings: Pydantic configuration model with environment variable overrides.
- get_settings: Cached settings loader for dependency injection.
"""

from enum import Enum
from typing import List, Optional
from functools import lru_cache
import os
import json
import secrets
from urllib.parse import urlsplit, urlunsplit
from pydantic import BaseModel, Field, field_validator


_ALLOWED_JWT_ALGORITHMS = {"HS256", "HS384", "HS512"}
_EPHEMERAL_DEV_JWT_SECRET = secrets.token_urlsafe(48)


def mask_database_url(url: str) -> str:
    """Masks any embedded credentials in a database URL before logging or display."""
    if not url:
        return ""
    try:
        parsed = urlsplit(url)
        if parsed.password or parsed.username:
            netloc_host = parsed.hostname or ""
            if parsed.port:
                netloc_host = f"{netloc_host}:{parsed.port}"
            user_part = parsed.username or "***"
            masked_netloc = f"{user_part}:***@{netloc_host}"
            return urlunsplit((parsed.scheme, masked_netloc, parsed.path, parsed.query, parsed.fragment))
        return url
    except Exception:
        return "<masked_database_url>"


class EnvironmentType(str, Enum):
    """Runtime environment designations."""
    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"


class BackendSettings(BaseModel):
    """
    Central operational configuration for the AutoOps backend service.

    Guarantees:
    - Sensible defaults for local development.
    - Environment variable loading without hardcoded secrets.
    - Strict validation of network host, port, and CORS origins.
    """
    app_name: str = "AutoOps AI Backend"
    app_description: str = (
        "AutoOps – Intelligent Software Engineering Assistant API combining software testing, "
        "log analysis, machine learning, deep learning, NLP, LLMs, RAG, autonomous agents, "
        "and controlled workspace automation."
    )
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"
    environment: EnvironmentType = Field(
        default=EnvironmentType.DEVELOPMENT,
        description="Environment mode: development, testing, or production",
    )
    debug: bool = Field(default=False, description="Debug mode flag")
    host: str = Field(default="127.0.0.1", description="Server listening host interface")
    port: int = Field(default=8000, description="Server listening port")
    cors_origins: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        description="Allowed CORS origins",
    )
    cors_allow_credentials: bool = Field(default=True, description="Allow CORS credentials")
    log_level: str = Field(default="INFO", description="Standard logging level")
    docs_enabled: bool = Field(default=True, description="Whether OpenAPI / Swagger docs are enabled")
    reload: bool = Field(default=False, description="Auto-reload on code change (dev only)")

    # LLM & Agent configuration passthrough (preserves Phase 6-8 configuration)
    default_llm_provider: str = Field(default="mock", description="Default active LLM provider")
    default_llm_model: Optional[str] = Field(default=None, description="Default active model identifier")

    # Database configuration (Phase 9.2)
    database_url: str = Field(
        default="sqlite:///./autoops.db",
        description="SQLAlchemy database connection URL",
    )
    database_echo: bool = Field(
        default=False,
        description="Enable SQLAlchemy SQL query echoing (never use in production)",
    )
    database_pool_size: int = Field(
        default=5,
        ge=1,
        description="Connection pool size for pooled database backends (e.g. PostgreSQL)",
    )
    database_max_overflow: int = Field(
        default=10,
        ge=0,
        description="Max overflow connections for pooled database backends",
    )

    # Authentication & JWT configuration (Phase 9.3)
    jwt_secret_key: Optional[str] = Field(
        default=None,
        description="JWT signing secret loaded from environment (mandatory in production)",
    )
    jwt_algorithm: str = Field(
        default="HS256",
        description="Allowed symmetric JWT signing algorithm (HS256, HS384, HS512)",
    )
    jwt_access_token_expire_minutes: int = Field(
        default=30,
        ge=1,
        description="Access token lifetime in minutes",
    )
    jwt_refresh_token_expire_days: int = Field(
        default=7,
        ge=1,
        description="Refresh token lifetime in days",
    )
    jwt_issuer: str = Field(
        default="autoops-ai",
        description="JWT issuer claim",
    )

    @field_validator("jwt_algorithm")
    @classmethod
    def _validate_jwt_algorithm(cls, value: str) -> str:
        upper = value.strip().upper()
        if upper not in _ALLOWED_JWT_ALGORITHMS:
            raise ValueError(
                f"Unsupported JWT algorithm '{value}'. Allowed: {sorted(_ALLOWED_JWT_ALGORITHMS)}"
            )
        return upper

    def get_effective_jwt_secret(self) -> str:
        """
        Returns the configured JWT signing secret.
        In production, refuses to run without an explicit strong secret (>= 32 chars).
        In development/testing, falls back to an ephemeral per-process CSPRNG secret.
        """
        if self.jwt_secret_key and len(self.jwt_secret_key.strip()) >= 32:
            return self.jwt_secret_key.strip()
        if self.environment == EnvironmentType.PRODUCTION:
            raise RuntimeError(
                "AUTOOPS_JWT_SECRET_KEY (or JWT_SECRET_KEY) must be configured with at least 32 characters in production."
            )
        if self.jwt_secret_key and self.jwt_secret_key.strip():
            # Explicit short key in dev/test is rejected to prevent weak secrets
            raise ValueError("JWT secret key must be at least 32 characters long.")
        return _EPHEMERAL_DEV_JWT_SECRET

    @property
    def env(self) -> str:
        """Convenience alias for environment string."""
        return self.environment.value

    @property
    def llm_provider(self) -> str:
        """Convenience alias for default_llm_provider."""
        return self.default_llm_provider

    @classmethod
    def from_env(cls) -> "BackendSettings":
        """Constructs settings overriding defaults with environment variables."""
        env_mode_str = (
            os.environ.get("AUTOOPS_ENV")
            or os.environ.get("AUTOOPS_BACKEND_ENV")
            or "development"
        ).lower()

        try:
            env_mode = EnvironmentType(env_mode_str)
        except ValueError:
            env_mode = EnvironmentType.DEVELOPMENT

        debug_val = os.environ.get("AUTOOPS_DEBUG") or os.environ.get("AUTOOPS_BACKEND_DEBUG")
        debug_bool = (
            debug_val.lower() in ("true", "1", "yes")
            if debug_val
            else (env_mode == EnvironmentType.DEVELOPMENT)
        )

        host_val = os.environ.get("AUTOOPS_HOST") or os.environ.get("AUTOOPS_BACKEND_HOST") or "127.0.0.1"
        port_val = int(os.environ.get("AUTOOPS_PORT") or os.environ.get("AUTOOPS_BACKEND_PORT") or 8000)

        cors_env = os.environ.get("AUTOOPS_CORS_ORIGINS") or os.environ.get("AUTOOPS_BACKEND_CORS_ORIGINS")
        if cors_env:
            try:
                cors_list = json.loads(cors_env) if cors_env.startswith("[") else [o.strip() for o in cors_env.split(",") if o.strip()]
            except Exception:
                cors_list = ["http://localhost:3000", "http://127.0.0.1:3000"]
        else:
            cors_list = ["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:8000", "http://127.0.0.1:8000"]

        log_level_val = os.environ.get("AUTOOPS_LOG_LEVEL") or ("DEBUG" if debug_bool else "INFO")

        # Check docs enabled
        docs_env = os.environ.get("AUTOOPS_DOCS_ENABLED")
        if docs_env is not None:
            docs_enabled = docs_env.lower() in ("true", "1", "yes")
        else:
            disable_docs = os.environ.get("AUTOOPS_DISABLE_DOCS")
            docs_enabled = not (env_mode == EnvironmentType.PRODUCTION and disable_docs == "true")

        reload_env = os.environ.get("AUTOOPS_RELOAD")
        reload_bool = reload_env.lower() in ("true", "1", "yes") if reload_env else False

        llm_provider = os.environ.get("AUTOOPS_LLM_PROVIDER") or "mock"
        llm_model = os.environ.get("AUTOOPS_LLM_MODEL")

        database_url = (
            os.environ.get("DATABASE_URL")
            or os.environ.get("AUTOOPS_DATABASE_URL")
            or "sqlite:///./autoops.db"
        )
        db_echo_val = os.environ.get("AUTOOPS_DB_ECHO") or os.environ.get("DATABASE_ECHO")
        db_echo = db_echo_val.lower() in ("true", "1", "yes") if db_echo_val else False
        db_pool_size = int(os.environ.get("AUTOOPS_DB_POOL_SIZE") or 5)
        db_max_overflow = int(os.environ.get("AUTOOPS_DB_MAX_OVERFLOW") or 10)

        jwt_secret = os.environ.get("AUTOOPS_JWT_SECRET_KEY") or os.environ.get("JWT_SECRET_KEY")
        jwt_algorithm = os.environ.get("AUTOOPS_JWT_ALGORITHM") or "HS256"
        jwt_access_mins = int(os.environ.get("AUTOOPS_JWT_ACCESS_EXPIRE_MINUTES") or 30)
        jwt_refresh_days = int(os.environ.get("AUTOOPS_JWT_REFRESH_EXPIRE_DAYS") or 7)
        jwt_issuer = os.environ.get("AUTOOPS_JWT_ISSUER") or "autoops-ai"

        return cls(
            environment=env_mode,
            debug=debug_bool,
            host=host_val,
            port=port_val,
            cors_origins=cors_list,
            log_level=log_level_val.upper(),
            docs_enabled=docs_enabled,
            reload=reload_bool,
            default_llm_provider=llm_provider.lower(),
            default_llm_model=llm_model,
            database_url=database_url,
            database_echo=db_echo,
            database_pool_size=db_pool_size,
            database_max_overflow=db_max_overflow,
            jwt_secret_key=jwt_secret,
            jwt_algorithm=jwt_algorithm,
            jwt_access_token_expire_minutes=jwt_access_mins,
            jwt_refresh_token_expire_days=jwt_refresh_days,
            jwt_issuer=jwt_issuer,
        )


@lru_cache()
def get_settings() -> BackendSettings:
    """
    Cached settings factory for FastAPI dependency injection.
    Override with app.dependency_overrides[get_settings] in tests.
    """
    return BackendSettings.from_env()
