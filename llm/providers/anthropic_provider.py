"""anthropic_provider.py - Anthropic Claude Hosted Provider Adapter.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.2)

Provides:
- AnthropicProvider: Adapter integrating Anthropic's Messages API (Claude 3.5 Sonnet, Claude 3.5 Haiku, etc.).
- Optional SDK import (raises SDKNotInstalledError only when called if package is missing).
- Dependency injection support for offline testing and mocking.
- Extracts system messages to Anthropic's top-level 'system' parameter.
- Normalizes token usage, stop reasons, and error classes.
"""

import time
from typing import Optional, Any, Dict, List, Tuple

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


class AnthropicProvider(BaseLLMProvider):
    """
    Adapter for Anthropic Claude models (e.g. claude-3-5-sonnet, claude-3-5-haiku).
    """

    DEFAULT_MODEL = "claude-3-5-sonnet-20241022"

    def __init__(self, config: Optional[ProviderConfig] = None, client: Optional[Any] = None):
        cfg = config or ProviderConfig(provider="anthropic", model=self.DEFAULT_MODEL)
        super().__init__(name="anthropic", config=cfg)
        self._client = client

    def _get_client(self) -> Any:
        """Lazily initializes the Anthropic SDK client or returns the injected mock client."""
        if self._client is not None:
            return self._client

        try:
            import anthropic
        except ImportError:
            raise SDKNotInstalledError(
                package_name="anthropic",
                install_cmd="pip install anthropic",
                provider=self.name
            )

        api_key = self.config.get_api_key()
        if not api_key:
            raise AuthenticationError(
                "Anthropic API key is missing. Set the ANTHROPIC_API_KEY environment variable "
                "or provide 'api_key' in ProviderConfig.",
                provider=self.name
            )

        kwargs: Dict[str, Any] = {"api_key": api_key}
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url
        if self.config.timeout:
            kwargs["timeout"] = self.config.timeout

        self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def check_availability(self) -> bool:
        """
        Checks if Anthropic SDK is installed and credentials exist.
        Performs no external network calls.
        """
        if self._client is not None:
            return True
        try:
            import anthropic  # noqa: F401
            return self.config.has_credentials()
        except ImportError:
            return False

    def _format_messages_for_anthropic(self, messages: List[ChatMessage]) -> Tuple[Optional[str], List[Dict[str, str]]]:
        """
        Anthropic requires the system prompt to be passed via a top-level 'system' parameter,
        and 'messages' must strictly alternate or contain only user/assistant roles.
        """
        system_prompts: List[str] = []
        anthropic_messages: List[Dict[str, str]] = []

        for m in messages:
            if m.role == "system":
                system_prompts.append(m.content)
            elif m.role in ("user", "assistant"):
                anthropic_messages.append({"role": m.role, "content": m.content})
            else:
                # Map other roles to user
                anthropic_messages.append({"role": "user", "content": f"[{m.role.upper()}]: {m.content}"})

        system_str = "\n\n".join(system_prompts).strip() if system_prompts else None

        # Anthropic requires at least one message in messages list
        if not anthropic_messages:
            anthropic_messages = [{"role": "user", "content": "Hello"}]

        return system_str, anthropic_messages

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Executes a message creation request via Anthropic and returns normalized LLMResponse."""
        client = self._get_client()

        model = request.model or self.config.model or self.DEFAULT_MODEL
        gen_cfg = request.config or self.config.default_generation_config

        messages = request.get_messages()
        if not messages:
            raise InvalidRequestError("Request contains no prompt or messages.", provider=self.name, model=model)

        system_prompt, formatted_messages = self._format_messages_for_anthropic(messages)

        # Default max_tokens is required by Anthropic
        max_tokens = 1024
        if gen_cfg:
            if isinstance(gen_cfg, GenerationConfig):
                max_tokens = gen_cfg.max_output_tokens or 1024
            elif isinstance(gen_cfg, dict):
                max_tokens = gen_cfg.get("max_tokens") or gen_cfg.get("max_output_tokens", 1024)

        params: Dict[str, Any] = {
            "model": model,
            "messages": formatted_messages,
            "max_tokens": max_tokens,
        }

        if system_prompt:
            params["system"] = system_prompt

        if gen_cfg:
            if isinstance(gen_cfg, GenerationConfig):
                params["temperature"] = gen_cfg.temperature
                if gen_cfg.top_p is not None:
                    params["top_p"] = gen_cfg.top_p
                if gen_cfg.stop_sequences:
                    params["stop_sequences"] = gen_cfg.stop_sequences
            elif isinstance(gen_cfg, dict):
                if "temperature" in gen_cfg:
                    params["temperature"] = gen_cfg["temperature"]
                if "top_p" in gen_cfg:
                    params["top_p"] = gen_cfg["top_p"]
                if "stop_sequences" in gen_cfg:
                    params["stop_sequences"] = gen_cfg["stop_sequences"]

        start_time = time.perf_counter()
        try:
            raw_response = client.messages.create(**params)
            latency = time.perf_counter() - start_time
        except Exception as exc:
            self._handle_exception(exc, model=model)

        # Parse normalized response
        try:
            text = ""
            if hasattr(raw_response, "content") and raw_response.content:
                text_blocks = [blk.text for blk in raw_response.content if hasattr(blk, "text")]
                text = "".join(text_blocks)

            finish_reason = getattr(raw_response, "stop_reason", FinishReason.STOP.value)
            if finish_reason == "end_turn":
                finish_reason = FinishReason.STOP.value
            elif finish_reason == "max_tokens":
                finish_reason = FinishReason.LENGTH.value

            usage = None
            if hasattr(raw_response, "usage") and raw_response.usage:
                u = raw_response.usage
                in_tok = getattr(u, "input_tokens", None)
                out_tok = getattr(u, "output_tokens", None)
                tot_tok = (in_tok + out_tok) if (in_tok is not None and out_tok is not None) else None
                usage = UsageInfo(input_tokens=in_tok, output_tokens=out_tok, total_tokens=tot_tok)

            return LLMResponse(
                text=text,
                provider=self.name,
                model=model,
                usage=usage,
                finish_reason=str(finish_reason),
                latency_seconds=latency,
                metadata={"id": getattr(raw_response, "id", None)},
                raw_response=raw_response
            )
        except Exception as parse_err:
            raise ProviderError(f"Failed to parse Anthropic response: {parse_err}", provider=self.name, model=model, original_error=parse_err)

    def _handle_exception(self, exc: Exception, model: str):
        """Maps Anthropic client exceptions to standardized AutoOps ProviderErrors."""
        exc_type = type(exc).__name__
        msg = str(exc)

        if "AuthenticationError" in exc_type or "401" in msg:
            raise AuthenticationError(f"Anthropic authentication failed: {msg}", provider=self.name, model=model, original_error=exc)
        elif "RateLimitError" in exc_type or "429" in msg or "rate limit" in msg.lower():
            raise RateLimitError(f"Anthropic rate limit or credit quota exceeded: {msg}", provider=self.name, model=model, original_error=exc)
        elif "APITimeoutError" in exc_type or "Timeout" in exc_type or "timed out" in msg.lower():
            raise TimeoutError(f"Anthropic request timed out: {msg}", provider=self.name, model=model, original_error=exc)
        elif "NotFoundError" in exc_type or "404" in msg or "not_found" in msg.lower():
            raise ModelNotFoundError(f"Anthropic model '{model}' not found: {msg}", provider=self.name, model=model, original_error=exc)
        elif "APIConnectionError" in exc_type or "ConnectionError" in exc_type:
            raise ProviderUnavailableError(f"Anthropic connection error: {msg}", provider=self.name, model=model, original_error=exc)
        elif "BadRequestError" in exc_type or "400" in msg:
            raise InvalidRequestError(f"Anthropic bad request: {msg}", provider=self.name, model=model, original_error=exc)
        else:
            raise ProviderError(f"Anthropic error ({exc_type}): {msg}", provider=self.name, model=model, original_error=exc)
