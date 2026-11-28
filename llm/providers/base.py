"""base.py - Common LLM Provider Abstraction, Request/Response Data Structures, and Error Hierarchy.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.2)

Provides:
1. Error Hierarchy:
   - ProviderError (base exception)
   - AuthenticationError (missing or invalid API key / token)
   - RateLimitError (exceeded rate limit / quota)
   - TimeoutError (request timed out)
   - ModelNotFoundError (model identifier does not exist on provider)
   - ProviderUnavailableError (server down, connection refused)
   - SDKNotInstalledError (optional client library not installed)
   - InvalidRequestError (bad prompt format, context length exceeded, etc.)

2. Normalized Data Structures:
   - ChatMessage: Standard role-based message representation.
   - UsageInfo: Exact token counts when reported (never fabricated).
   - FinishReason: Canonical finish reason (stop, length, content_filter, etc.).
   - LLMRequest: Input payload with prompt/messages, generation config, and metadata.
   - LLMResponse: Normalized result with text, metadata, usage, and finish reason.

3. BaseLLMProvider: Abstract base class for all hosted and local LLM integrations.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, field
import enum
import time


# ==============================================================================
# 1. Error Hierarchy
# ==============================================================================

class ProviderError(Exception):
    """Base exception for all LLM provider errors."""
    def __init__(self, message: str, provider: Optional[str] = "unknown", model: Optional[str] = None, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.message = message
        self.provider = provider or "unknown"
        self.model = model
        self.original_error = original_error

    def __str__(self) -> str:
        prov_info = f"[{self.provider}" + (f":{self.model}" if self.model else "") + "]"
        return f"{prov_info} {self.message}"


class AuthenticationError(ProviderError):
    """Raised when authentication credentials (API keys, tokens) are missing or rejected."""
    pass


class RateLimitError(ProviderError):
    """Raised when request rate limits or billing quotas have been exceeded."""
    pass


class TimeoutError(ProviderError):
    """Raised when a provider request times out."""
    pass


class ModelNotFoundError(ProviderError):
    """Raised when the requested model name is not available on the provider."""
    pass


class ProviderUnavailableError(ProviderError):
    """Raised when the provider endpoint or local daemon is unreachable / down."""
    pass


class SDKNotInstalledError(ProviderError):
    """Raised when an optional third-party SDK is required but not installed."""
    def __init__(self, package_name: str, install_cmd: str, provider: str = "unknown"):
        msg = (
            f"Optional SDK package '{package_name}' is not installed for provider '{provider}'. "
            f"To enable this provider, run: {install_cmd}"
        )
        super().__init__(message=msg, provider=provider)
        self.package_name = package_name
        self.install_cmd = install_cmd


class InvalidRequestError(ProviderError):
    """Raised when the request payload is malformed or violates provider constraints."""
    pass


# ==============================================================================
# 2. Normalized Data Structures
# ==============================================================================

class FinishReason(str, enum.Enum):
    """Canonical termination reason for text generation."""
    STOP = "stop"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    TOOL_CALLS = "tool_calls"
    TIMEOUT = "timeout"
    ERROR = "error"
    UNKNOWN = "unknown"


@dataclass
class ChatMessage:
    """Standardized message format across chat completion APIs."""
    role: str
    content: str
    name: Optional[str] = None

    def to_dict(self) -> Dict[str, str]:
        res = {"role": self.role, "content": self.content}
        if self.name:
            res["name"] = self.name
        return res

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatMessage":
        return cls(
            role=data.get("role", "user"),
            content=data.get("content", ""),
            name=data.get("name")
        )


@dataclass
class UsageInfo:
    """
    Token usage telemetry.
    Note: Values are Optional and MUST remain None if the provider does not report them.
    Never fabricate token counts.
    """
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None

    def to_dict(self) -> Dict[str, Optional[int]]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens
        }


@dataclass
class LLMRequest:
    """
    Normalized request payload passed to any LLM provider.
    Accepts either a single text prompt or a list of ChatMessage/dict objects.
    """
    prompt: Optional[str] = None
    messages: Optional[List[Union[ChatMessage, Dict[str, str]]]] = None
    model: Optional[str] = None
    config: Optional[Any] = None  # GenerationConfig or dict
    timeout: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_messages(self) -> List[ChatMessage]:
        """Returns messages as a list of ChatMessage instances."""
        if self.messages:
            result = []
            for m in self.messages:
                if isinstance(m, ChatMessage):
                    result.append(m)
                elif isinstance(m, dict):
                    result.append(ChatMessage.from_dict(m))
            return result
        elif self.prompt:
            return [ChatMessage(role="user", content=self.prompt)]
        return []

    def get_prompt_text(self) -> str:
        """Flattens input into a single string for text completion endpoints."""
        if self.prompt:
            return self.prompt
        if self.messages:
            lines = []
            for m in self.get_messages():
                lines.append(f"{m.role.upper()}: {m.content}")
            return "\n\n".join(lines)
        return ""


@dataclass
class LLMResponse:
    """Normalized response payload returned by any LLM provider."""
    text: str
    provider: str
    model: str
    usage: Optional[UsageInfo] = None
    finish_reason: Optional[str] = None
    latency_seconds: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw_response: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "provider": self.provider,
            "model": self.model,
            "usage": self.usage.to_dict() if self.usage else None,
            "finish_reason": self.finish_reason,
            "latency_seconds": self.latency_seconds,
            "metadata": self.metadata
        }


# ==============================================================================
# 3. Base Provider Abstraction
# ==============================================================================

class BaseLLMProvider(ABC):
    """
    Abstract interface for all LLM providers (hosted and local).
    """

    def __init__(self, name: str, config: Optional[Any] = None):
        self.name = name
        self.config = config

    @property
    def provider_name(self) -> str:
        """Normalized identifier for the provider (e.g. 'openai', 'anthropic', 'gemini', 'ollama')."""
        return self.name

    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Executes a completion or chat request and returns a normalized LLMResponse.
        Raises appropriate subclasses of ProviderError on failure.
        """
        pass

    @abstractmethod
    def check_availability(self) -> bool:
        """
        Checks whether the provider is configured and its SDK is available.
        Must NOT perform unnecessary or billable network requests.
        """
        pass

    def generate_text(self, prompt: str, model: Optional[str] = None, config: Optional[Any] = None, **kwargs) -> str:
        """Convenience method returning just the generated string text."""
        req = LLMRequest(prompt=prompt, model=model, config=config, metadata=kwargs)
        resp = self.generate(req)
        return resp.text
