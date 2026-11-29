"""gemini_provider.py - Google Gemini Hosted Provider Adapter.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.2)

Provides:
- GeminiProvider: Adapter integrating Google Gemini API (gemini-2.5-flash, gemini-1.5-pro).
- Optional SDK import (supports google-genai or google-generativeai).
- Dependency injection support for offline testing and mocking.
- Normalizes token usage from usage_metadata, candidates finish reasons, and Google API exceptions.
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
    ChatMessage,
)
from .config import ProviderConfig
from ..fundamentals.generation_config import GenerationConfig


class GeminiProvider(BaseLLMProvider):
    """
    Adapter for Google Gemini models (e.g. gemini-2.5-flash, gemini-1.5-pro).
    """

    DEFAULT_MODEL = "gemini-2.5-flash"

    def __init__(self, config: Optional[ProviderConfig] = None, client: Optional[Any] = None):
        cfg = config or ProviderConfig(provider="gemini", model=self.DEFAULT_MODEL)
        super().__init__(name="gemini", config=cfg)
        self._client = client

    def _get_client(self) -> Any:
        """Lazily initializes the Google Gemini SDK client or returns the injected mock client."""
        if self._client is not None:
            return self._client

        # Check for google.genai or google.generativeai
        has_new_sdk = False
        has_legacy_sdk = False
        try:
            from google import genai
            has_new_sdk = True
        except ImportError:
            try:
                import google.generativeai as genai_legacy
                has_legacy_sdk = True
            except ImportError:
                raise SDKNotInstalledError(
                    package_name="google-genai",
                    install_cmd="pip install google-genai",
                    provider=self.name
                )

        api_key = self.config.get_api_key()
        if not api_key:
            raise AuthenticationError(
                "Gemini API key is missing. Set the GEMINI_API_KEY environment variable "
                "or provide 'api_key' in ProviderConfig.",
                provider=self.name
            )

        if has_new_sdk:
            from google import genai
            self._client = genai.Client(api_key=api_key)
        else:
            import google.generativeai as genai_legacy
            genai_legacy.configure(api_key=api_key)
            self._client = genai_legacy

        return self._client

    def check_availability(self) -> bool:
        """
        Checks if Google Gemini SDK is installed and credentials exist.
        Performs no external network calls.
        """
        if self._client is not None:
            return True
        try:
            from google import genai  # noqa: F401
            return self.config.has_credentials()
        except ImportError:
            try:
                import google.generativeai  # noqa: F401
                return self.config.has_credentials()
            except ImportError:
                return False

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Executes content generation via Google Gemini and returns normalized LLMResponse."""
        client = self._get_client()

        model = request.model or self.config.model or self.DEFAULT_MODEL
        gen_cfg = request.config or self.config.default_generation_config

        messages = request.get_messages()
        if not messages:
            raise InvalidRequestError("Request contains no prompt or messages.", provider=self.name, model=model)

        # Build contents structure: can be string or list of contents
        if len(messages) == 1 and messages[0].role in ("user", "system"):
            contents = messages[0].content
        else:
            contents = []
            for m in messages:
                role = "user" if m.role in ("user", "system") else "model"
                contents.append({"role": role, "parts": [{"text": m.content}]})

        # Build generation configuration options
        config_dict: Dict[str, Any] = {}
        if gen_cfg:
            if isinstance(gen_cfg, GenerationConfig):
                config_dict["temperature"] = gen_cfg.temperature
                if gen_cfg.top_p is not None:
                    config_dict["top_p"] = gen_cfg.top_p
                if gen_cfg.top_k is not None:
                    config_dict["top_k"] = gen_cfg.top_k
                if gen_cfg.max_output_tokens:
                    config_dict["max_output_tokens"] = gen_cfg.max_output_tokens
                if gen_cfg.stop_sequences:
                    config_dict["stop_sequences"] = gen_cfg.stop_sequences
            elif isinstance(gen_cfg, dict):
                config_dict.update(gen_cfg)

        start_time = time.perf_counter()
        try:
            # Handle client types (direct instance / mock vs new Client vs legacy module)
            if hasattr(client, "generate_content"):
                # Mock, GenerativeModel instance, or custom adapter
                raw_response = client.generate_content(
                    contents=contents,
                    model=model,
                    config=config_dict
                )
            elif hasattr(client, "models") and hasattr(client.models, "generate_content"):
                # google.genai Client style
                raw_response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config_dict if config_dict else None
                )
            elif hasattr(client, "GenerativeModel"):
                # google.generativeai legacy module style
                model_inst = client.GenerativeModel(model_name=model)
                raw_response = model_inst.generate_content(
                    contents=contents,
                    generation_config=config_dict if config_dict else None
                )
            else:
                raise ProviderError(f"Unsupported Gemini client interface: {type(client)}", provider=self.name, model=model)

            latency = time.perf_counter() - start_time
        except Exception as exc:
            self._handle_exception(exc, model=model)

        # Parse normalized response
        try:
            text = ""
            if hasattr(raw_response, "text"):
                text = raw_response.text or ""
            elif hasattr(raw_response, "candidates") and raw_response.candidates:
                first_cand = raw_response.candidates[0]
                if hasattr(first_cand, "content") and hasattr(first_cand.content, "parts"):
                    text = "".join(getattr(p, "text", "") for p in first_cand.content.parts)

            finish_reason = FinishReason.STOP.value
            if hasattr(raw_response, "candidates") and raw_response.candidates:
                first_cand = raw_response.candidates[0]
                fr_raw = getattr(first_cand, "finish_reason", None)
                if fr_raw is not None:
                    fr_str = str(fr_raw).upper()
                    if "STOP" in fr_str:
                        finish_reason = FinishReason.STOP.value
                    elif "MAX_TOKENS" in fr_str or "LENGTH" in fr_str:
                        finish_reason = FinishReason.LENGTH.value
                    elif "SAFETY" in fr_str or "RECITATION" in fr_str:
                        finish_reason = FinishReason.CONTENT_FILTER.value
                    else:
                        finish_reason = str(fr_raw).lower()

            usage = None
            if hasattr(raw_response, "usage_metadata") and raw_response.usage_metadata:
                u = raw_response.usage_metadata
                usage = UsageInfo(
                    input_tokens=getattr(u, "prompt_token_count", None),
                    output_tokens=getattr(u, "candidates_token_count", None),
                    total_tokens=getattr(u, "total_token_count", None)
                )

            return LLMResponse(
                text=text,
                provider=self.name,
                model=model,
                usage=usage,
                finish_reason=finish_reason,
                latency_seconds=latency,
                metadata={},
                raw_response=raw_response
            )
        except Exception as parse_err:
            raise ProviderError(f"Failed to parse Gemini response: {parse_err}", provider=self.name, model=model, original_error=parse_err)

    def _handle_exception(self, exc: Exception, model: str):
        """Maps Google Gemini exceptions to standardized AutoOps ProviderErrors."""
        exc_type = type(exc).__name__
        msg = str(exc)

        if "PermissionDenied" in exc_type or "Unauthenticated" in exc_type or "401" in msg or "403" in msg or "API key not valid" in msg:
            raise AuthenticationError(f"Gemini authentication failed: {msg}", provider=self.name, model=model, original_error=exc)
        elif "ResourceExhausted" in exc_type or "429" in msg or "quota" in msg.lower():
            raise RateLimitError(f"Gemini quota or rate limit exceeded: {msg}", provider=self.name, model=model, original_error=exc)
        elif "DeadlineExceeded" in exc_type or "Timeout" in exc_type or "timed out" in msg.lower():
            raise TimeoutError(f"Gemini request timed out: {msg}", provider=self.name, model=model, original_error=exc)
        elif "NotFound" in exc_type or "404" in msg or "is not found" in msg.lower():
            raise ModelNotFoundError(f"Gemini model '{model}' not found: {msg}", provider=self.name, model=model, original_error=exc)
        elif "Unavailable" in exc_type or "ConnectionError" in exc_type:
            raise ProviderUnavailableError(f"Gemini service unavailable: {msg}", provider=self.name, model=model, original_error=exc)
        elif "InvalidArgument" in exc_type:
            raise InvalidRequestError(f"Gemini invalid argument: {msg}", provider=self.name, model=model, original_error=exc)
        else:
            raise ProviderError(f"Gemini error ({exc_type}): {msg}", provider=self.name, model=model, original_error=exc)
