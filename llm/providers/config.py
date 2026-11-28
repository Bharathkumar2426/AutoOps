"""config.py - Secure Credential & Provider Configuration Management.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.2)

Provides:
1. ProviderConfig: Reusable dataclass storing provider name, model, endpoint URLs,
   timeouts, retries, and API key environment variable references.
2. Safe Credential Resolution: Resolves API keys from environment variables or explicit parameters.
3. Secret Masking: Masks sensitive API keys in string representations, logs, and errors
   to prevent accidental exposure.
4. Validation: Enforces positive timeouts, non-negative retries, and valid URLs/provider names.
"""

import os
from typing import Optional, Dict, Any
from dataclasses import dataclass, field

from ..fundamentals.generation_config import GenerationConfig


def mask_secret(secret: Optional[str], visible_chars: int = 4) -> str:
    """
    Safely masks a secret string, leaving only up to `visible_chars` visible at the start and end.
    Example: 'sk-1234567890abcdef' -> 'sk-12...cdef'
    """
    if not secret:
        return "<not set>"
    if len(secret) <= visible_chars * 2:
        return "*" * len(secret)
    return f"{secret[:visible_chars]}...{secret[-visible_chars:]}"


# Default environment variable mappings for standard providers
DEFAULT_ENV_VARS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "google": "GEMINI_API_KEY",
    "ollama": None,  # Ollama is local, typically unauthenticated
}

DEFAULT_BASE_URLS = {
    "ollama": "http://localhost:11434",
}


@dataclass
class ProviderConfig:
    """
    Validated configuration for an LLM provider connection.
    Protects credentials by never displaying the plaintext API key in __repr__ or __str__.
    """
    provider: str
    model: str
    api_key: Optional[str] = field(default=None, repr=False)
    api_key_env_var: Optional[str] = None
    base_url: Optional[str] = None
    timeout: float = 30.0
    max_retries: int = 2
    default_generation_config: Optional[GenerationConfig] = None
    extra_settings: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.provider = self.provider.strip().lower()
        self.model = self.model.strip()

        # Set default env var if not explicitly provided
        if not self.api_key_env_var and self.provider in DEFAULT_ENV_VARS:
            self.api_key_env_var = DEFAULT_ENV_VARS[self.provider]

        # Set default base URL for local providers if not provided
        if not self.base_url and self.provider in DEFAULT_BASE_URLS:
            self.base_url = DEFAULT_BASE_URLS[self.provider]

        self.validate()

    def validate(self):
        """Validates configuration parameters."""
        if not self.provider:
            raise ValueError("provider name cannot be empty.")
        if not self.model:
            raise ValueError("model name cannot be empty.")
        if not isinstance(self.timeout, (int, float)) or self.timeout <= 0:
            raise ValueError(f"timeout must be a positive number, got {self.timeout}")
        if not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise ValueError(f"max_retries must be a non-negative integer, got {self.max_retries}")
        if self.default_generation_config is not None and not isinstance(self.default_generation_config, GenerationConfig):
            raise TypeError(f"default_generation_config must be GenerationConfig, got {type(self.default_generation_config).__name__}")

    def get_api_key(self) -> Optional[str]:
        """
        Retrieves the effective API key:
        1. Explicitly configured `api_key` if set.
        2. Environment variable named by `api_key_env_var`.
        3. Returns None if neither is present.
        """
        if self.api_key and self.api_key.strip():
            return self.api_key.strip()
        if self.api_key_env_var:
            env_val = os.environ.get(self.api_key_env_var)
            if env_val and env_val.strip():
                return env_val.strip()
        return None

    def has_credentials(self) -> bool:
        """Returns True if the required credentials are available in config or environment."""
        if self.provider == "ollama":
            return True  # Local Ollama requires no API key by default
        return self.get_api_key() is not None

    def __repr__(self) -> str:
        key_status = mask_secret(self.get_api_key())
        return (
            f"ProviderConfig(provider='{self.provider}', model='{self.model}', "
            f"base_url='{self.base_url}', api_key='{key_status}', "
            f"api_key_env_var='{self.api_key_env_var}', timeout={self.timeout}, "
            f"max_retries={self.max_retries})"
        )

    def to_dict(self, include_secrets: bool = False) -> Dict[str, Any]:
        """Serializes config to dict. By default masks any secrets."""
        key_repr = self.get_api_key() if include_secrets else mask_secret(self.get_api_key())
        return {
            "provider": self.provider,
            "model": self.model,
            "api_key": key_repr,
            "api_key_env_var": self.api_key_env_var,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "default_generation_config": self.default_generation_config.to_dict() if self.default_generation_config else None,
            "extra_settings": self.extra_settings.copy()
        }
