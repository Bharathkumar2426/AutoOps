"""openai_provider.py - OpenAI Hosted Provider Adapter.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.2)

Provides:
- OpenAIProvider: Adapter integrating OpenAI's Chat Completions API.
- Optional SDK import (raises SDKNotInstalledError only when called if package is missing).
- Dependency injection support for mocking/testing without external API access or credentials.
- Normalizes token usage, finish reasons, and provider-specific exceptions.
"""

import time
from typing import Optional, Any, Dict, List

from .base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    UsageInfo,
    FinishReason,
    AuthenticationError,
    RateLimitError,
    TimeoutError,
    ModelNotFoundError,
    ProviderUnavailableError,
    InvalidRequestError,
    SDKNotInstalledError,
    ProviderError,
)
from .config import ProviderConfig
from ..fundamentals.generation_config import GenerationConfig


class OpenAIProvider(BaseLLMProvider):
    """
    Adapter for OpenAI chat completion models (e.g. gpt-4o, gpt-4o-mini).
    """

    DEFAULT_MODEL = "gpt-4o-mini"

    def __init__(self, config: Optional[ProviderConfig] = None, client: Optional[Any] = None):
        cfg = config or ProviderConfig(provider="openai", model=self.DEFAULT_MODEL)
        super().__init__(name="openai", config=cfg)
        self._client = client

    def _get_client(self) -> Any:
        """Lazily initializes the OpenAI SDK client or returns the injected mock client."""
        if self._client is not None:
            return self._client

        try:
            import openai
        except ImportError:
            raise SDKNotInstalledError(
                package_name="openai",
                install_cmd="pip install openai",
                provider=self.name
            )

        api_key = self.config.get_api_key()
        if not api_key:
            raise AuthenticationError(
                "OpenAI API key is missing. Set the OPENAI_API_KEY environment variable "
                "or provide 'api_key' in ProviderConfig.",
                provider=self.name
            )

        kwargs: Dict[str, Any] = {"api_key": api_key}
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url
        if self.config.timeout:
            kwargs["timeout"] = self.config.timeout

        self._client = openai.OpenAI(**kwargs)
        return self._client

    def check_availability(self) -> bool:
        """
        Checks if OpenAI SDK is installed and credentials exist.
        Performs no external network calls.
        """
        if self._client is not None:
            return True
        try:
            import openai  # noqa: F401
            return self.config.has_credentials()
        except ImportError:
            return False

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Executes a chat completion request via OpenAI and returns normalized LLMResponse."""
        client = self._get_client()

        model = request.model or self.config.model or self.DEFAULT_MODEL
        gen_cfg = request.config or self.config.default_generation_config

        # Format messages
        messages = [m.to_dict() for m in request.get_messages()]
        if not messages:
            raise InvalidRequestError("Request contains no prompt or messages.", provider=self.name, model=model)

        # Build parameters
        params: Dict[str, Any] = {
            "model": model,
            "messages": messages,
        }

        if request.timeout:
            params["timeout"] = request.timeout
        elif self.config.timeout:
            params["timeout"] = self.config.timeout

        if gen_cfg:
            if isinstance(gen_cfg, GenerationConfig):
                params["temperature"] = gen_cfg.temperature
                if gen_cfg.top_p is not None:
                    params["top_p"] = gen_cfg.top_p
                if gen_cfg.max_output_tokens:
                    params["max_tokens"] = gen_cfg.max_output_tokens
                if gen_cfg.stop_sequences:
                    params["stop"] = gen_cfg.stop_sequences
                if gen_cfg.presence_penalty:
                    params["presence_penalty"] = gen_cfg.presence_penalty
                if gen_cfg.frequency_penalty:
                    params["frequency_penalty"] = gen_cfg.frequency_penalty
            elif isinstance(gen_cfg, dict):
                params.update(gen_cfg)

        start_time = time.perf_counter()
        try:
            raw_response = client.chat.completions.create(**params)
            latency = time.perf_counter() - start_time
        except Exception as exc:
            self._handle_exception(exc, model=model)

        # Parse normalized response
        try:
            choice = raw_response.choices[0]
            text = choice.message.content or ""
            finish_reason = getattr(choice, "finish_reason", FinishReason.STOP.value)

            usage = None
            if hasattr(raw_response, "usage") and raw_response.usage:
                u = raw_response.usage
                usage = UsageInfo(
                    input_tokens=getattr(u, "prompt_tokens", None),
                    output_tokens=getattr(u, "completion_tokens", None),
                    total_tokens=getattr(u, "total_tokens", None)
                )

            return LLMResponse(
                text=text,
                provider=self.name,
                model=model,
                usage=usage,
                finish_reason=str(finish_reason),
                latency_seconds=latency,
                metadata={"system_fingerprint": getattr(raw_response, "system_fingerprint", None)},
                raw_response=raw_response
            )
        except Exception as parse_err:
            raise ProviderError(f"Failed to parse OpenAI response: {parse_err}", provider=self.name, model=model, original_error=parse_err)

    def _handle_exception(self, exc: Exception, model: str):
        """Maps OpenAI client exceptions to standardized AutoOps ProviderErrors."""
        exc_type = type(exc).__name__
        msg = str(exc)

        if "AuthenticationError" in exc_type or "Unauthorized" in msg:
            raise AuthenticationError(f"OpenAI authentication failed: {msg}", provider=self.name, model=model, original_error=exc)
        elif "RateLimitError" in exc_type or "quota" in msg.lower() or "rate limit" in msg.lower():
            raise RateLimitError(f"OpenAI rate limit or quota exceeded: {msg}", provider=self.name, model=model, original_error=exc)
        elif "APITimeoutError" in exc_type or "Timeout" in exc_type or "timed out" in msg.lower():
            raise TimeoutError(f"OpenAI request timed out: {msg}", provider=self.name, model=model, original_error=exc)
        elif "NotFoundError" in exc_type or "does not exist" in msg.lower():
            raise ModelNotFoundError(f"OpenAI model '{model}' not found: {msg}", provider=self.name, model=model, original_error=exc)
        elif "APIConnectionError" in exc_type or "ConnectionError" in exc_type:
            raise ProviderUnavailableError(f"OpenAI connection error: {msg}", provider=self.name, model=model, original_error=exc)
        elif "BadRequestError" in exc_type:
            raise InvalidRequestError(f"OpenAI bad request: {msg}", provider=self.name, model=model, original_error=exc)
        else:
            raise ProviderError(f"OpenAI error ({exc_type}): {msg}", provider=self.name, model=model, original_error=exc)
