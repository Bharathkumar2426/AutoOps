"""manager.py - Provider Management, Model Routing, and Safe Fallback Execution.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.2)

Provides:
- ProviderManager: Centralized registry managing configured hosted and local LLM providers.
- Model and Provider Routing: Direct routing of LLMRequests to target providers.
- Safe Fallback Execution:
  * Only engages fallback when explicitly configured (never switches silently).
  * Non-transient errors (such as AuthenticationError or InvalidRequestError) abort immediately.
  * Transient errors (TimeoutError, RateLimitError, ProviderUnavailableError) undergo bounded retries,
    then proceed to explicitly designated fallbacks.
  * Preserves full failure history and diagnostic audit trail.
"""

import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field

from .base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
    AuthenticationError,
    InvalidRequestError,
    TimeoutError,
    RateLimitError,
    ProviderUnavailableError,
    SDKNotInstalledError,
    ModelNotFoundError,
)
from .config import ProviderConfig
from .openai_provider import OpenAIProvider
from .anthropic_provider import AnthropicProvider
from .gemini_provider import GeminiProvider
from .ollama_provider import OllamaProvider


class FallbackError(ProviderError):
    """Raised when primary provider and all explicit fallback providers fail."""
    def __init__(self, message: str, errors: List[Exception], provider: str = "multi"):
        super().__init__(message=message, provider=provider)
        self.errors = errors

    def __str__(self) -> str:
        error_details = "; ".join(f"{type(e).__name__}: {str(e)}" for e in self.errors)
        return f"{self.message} (Attempted failures: [{error_details}])"


class ProviderManager:
    """
    Registry and deterministic router for LLM providers.
    """

    def __init__(self, default_provider: Optional[str] = None):
        self._providers: Dict[str, BaseLLMProvider] = {}
        self._default_provider_name: Optional[str] = default_provider

    def register_provider(
        self,
        name: str,
        provider: BaseLLMProvider,
        is_default: bool = False
    ) -> "ProviderManager":
        """Registers a provider instance under a canonical name."""
        norm_name = name.strip().lower()
        self._providers[norm_name] = provider
        if is_default or self._default_provider_name is None:
            self._default_provider_name = norm_name
        return self

    def unregister_provider(self, name: str) -> bool:
        """Removes a provider from the registry."""
        norm_name = name.strip().lower()
        if norm_name in self._providers:
            del self._providers[norm_name]
            if self._default_provider_name == norm_name:
                self._default_provider_name = next(iter(self._providers.keys())) if self._providers else None
            return True
        return False

    def get_provider(self, name: Optional[str] = None) -> BaseLLMProvider:
        """Retrieves a provider by name, or returns the default provider."""
        target_name = (name or self._default_provider_name or "").strip().lower()
        if not target_name:
            raise ProviderError("No provider specified and no default provider has been registered.")

        if target_name not in self._providers:
            available = list(self._providers.keys())
            raise ProviderError(
                f"Provider '{target_name}' is not registered. Available providers: {available}"
            )

        return self._providers[target_name]

    @property
    def default_provider(self) -> Optional[str]:
        return self._default_provider_name

    def set_default_provider(self, name: str):
        norm_name = name.strip().lower()
        if norm_name not in self._providers:
            raise ProviderError(f"Cannot set unknown provider '{name}' as default.")
        self._default_provider_name = norm_name

    def list_providers(self) -> List[str]:
        """Returns the list of registered provider names."""
        return list(self._providers.keys())

    def check_availability(self, name: Optional[str] = None) -> bool:
        """
        Checks if the designated provider (or default) is configured and available
        without making network requests.
        """
        try:
            prov = self.get_provider(name)
            return prov.check_availability()
        except ProviderError:
            return False

    def is_transient_error(self, exc: Exception) -> bool:
        """
        Determines if an exception is considered transient and eligible for retry/fallback.
        Authentication and invalid requests are permanent failures and MUST NOT be retried.
        """
        if isinstance(exc, (AuthenticationError, InvalidRequestError, SDKNotInstalledError)):
            return False
        if isinstance(exc, (TimeoutError, RateLimitError, ProviderUnavailableError)):
            return True
        return False

    def generate(
        self,
        request: LLMRequest,
        provider_name: Optional[str] = None,
        fallback_providers: Optional[List[str]] = None,
        max_retries: int = 1
    ) -> LLMResponse:
        """
        Routes an LLMRequest to the target provider.

        Fallback & Retry Rules:
        1. Fallbacks only execute if explicitly provided in `fallback_providers`.
        2. Non-transient failures (AuthenticationError, InvalidRequestError, SDKNotInstalledError)
           immediately fail and NEVER invoke fallbacks.
        3. Transient errors (TimeoutError, RateLimitError, ProviderUnavailableError) are retried
           up to `max_retries` before transitioning to the next explicit fallback provider.
        4. Full execution audit trail is recorded in response metadata['fallback_trail'].
        """
        target_name = (provider_name or self._default_provider_name or "").strip().lower()
        primary_provider = self.get_provider(target_name)

        # Plan execution sequence: primary followed by explicit fallbacks
        execution_chain: List[str] = [target_name]
        if fallback_providers:
            for fb in fallback_providers:
                fb_norm = fb.strip().lower()
                if fb_norm != target_name and fb_norm not in execution_chain:
                    execution_chain.append(fb_norm)

        trail: List[Dict[str, Any]] = []
        errors: List[Exception] = []

        for provider_id in execution_chain:
            try:
                curr_provider = self.get_provider(provider_id)
            except ProviderError as reg_err:
                errors.append(reg_err)
                trail.append({
                    "provider": provider_id,
                    "status": "failed",
                    "error": str(reg_err),
                    "error_type": type(reg_err).__name__
                })
                continue

            attempts = 0
            while attempts <= max_retries:
                attempts += 1
                try:
                    resp = curr_provider.generate(request)
                    # Successful generation
                    if trail:
                        resp.metadata["fallback_trail"] = trail
                    return resp
                except Exception as exc:
                    trail.append({
                        "provider": provider_id,
                        "attempt": attempts,
                        "status": "failed",
                        "error": str(exc),
                        "error_type": type(exc).__name__
                    })
                    errors.append(exc)

                    # Non-transient errors: abort entire chain immediately
                    if not self.is_transient_error(exc):
                        raise exc

                    # If transient and retries remain for current provider, retry
                    if attempts <= max_retries:
                        time.sleep(0.01)  # Minimal backoff in offline/unit environments
                        continue
                    else:
                        # Exceeded retries on this provider, break inner loop to try next fallback
                        break

        # All providers in the execution chain failed
        raise FallbackError(
            f"Primary provider '{target_name}' and all fallbacks failed.",
            errors=errors,
            provider=target_name
        )


def create_default_provider_manager() -> ProviderManager:
    """
    Factory creating a ProviderManager populated with standard adapter instances
    (openai, anthropic, gemini, ollama). Default is set to 'ollama' (offline-first local model).
    """
    mgr = ProviderManager()
    mgr.register_provider("openai", OpenAIProvider(), is_default=False)
    mgr.register_provider("anthropic", AnthropicProvider(), is_default=False)
    mgr.register_provider("gemini", GeminiProvider(), is_default=False)
    mgr.register_provider("ollama", OllamaProvider(), is_default=True)
    return mgr
