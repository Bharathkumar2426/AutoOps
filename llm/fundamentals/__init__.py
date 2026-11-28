"""llm/fundamentals - LLM Fundamentals, Token Utilities, and Model Registry.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)
"""

from .concepts import (
    LLMConcept,
    CONCEPTS_REGISTRY,
    get_concept,
    list_concepts,
)
from .token_utils import (
    estimate_token_count,
    estimate_message_tokens,
    estimate_total_request_tokens,
    validate_context_window,
    calculate_remaining_context,
    CHARS_PER_TOKEN_PROSE,
    CHARS_PER_TOKEN_CODE_OR_LOG,
)
from .generation_config import (
    GenerationConfig,
)
from .model_registry import (
    ModelMetadata,
    ModelRegistry,
)
from .model_selection import (
    ModelSelector,
)

__all__ = [
    "LLMConcept",
    "CONCEPTS_REGISTRY",
    "get_concept",
    "list_concepts",
    "estimate_token_count",
    "estimate_message_tokens",
    "estimate_total_request_tokens",
    "validate_context_window",
    "calculate_remaining_context",
    "CHARS_PER_TOKEN_PROSE",
    "CHARS_PER_TOKEN_CODE_OR_LOG",
    "GenerationConfig",
    "ModelMetadata",
    "ModelRegistry",
    "ModelSelector",
]
