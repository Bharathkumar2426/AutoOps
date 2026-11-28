"""llm.providers - Hosted and Local LLM Provider Integrations.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.2)

Provides:
- Base abstractions: BaseLLMProvider, LLMRequest, LLMResponse, UsageInfo, ChatMessage, FinishReason.
- Error hierarchy: ProviderError, AuthenticationError, RateLimitError, TimeoutError,
  ModelNotFoundError, ProviderUnavailableError, SDKNotInstalledError, InvalidRequestError.
- Configuration: ProviderConfig, mask_secret.
- Providers: OpenAIProvider, AnthropicProvider, GeminiProvider, OllamaProvider.
- Management & Routing: ProviderManager, FallbackError, create_default_provider_manager.
"""

from .base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    UsageInfo,
    ChatMessage,
    FinishReason,
    ProviderError,
    AuthenticationError,
    RateLimitError,
    TimeoutError,
    ModelNotFoundError,
    ProviderUnavailableError,
    SDKNotInstalledError,
    InvalidRequestError,
)

from .config import (
    ProviderConfig,
    mask_secret,
)

from .openai_provider import OpenAIProvider
from .anthropic_provider import AnthropicProvider
from .gemini_provider import GeminiProvider
from .ollama_provider import OllamaProvider

from .manager import (
    ProviderManager,
    FallbackError,
    create_default_provider_manager,
)

__all__ = [
    "BaseLLMProvider",
    "LLMRequest",
    "LLMResponse",
    "UsageInfo",
    "ChatMessage",
    "FinishReason",
    "ProviderError",
    "AuthenticationError",
    "RateLimitError",
    "TimeoutError",
    "ModelNotFoundError",
    "ProviderUnavailableError",
    "SDKNotInstalledError",
    "InvalidRequestError",
    "ProviderConfig",
    "mask_secret",
    "OpenAIProvider",
    "AnthropicProvider",
    "GeminiProvider",
    "OllamaProvider",
    "ProviderManager",
    "FallbackError",
    "create_default_provider_manager",
]
