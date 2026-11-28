"""token_utils.py - Approximate Token and Context Window Utilities.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)

Provides lightweight, offline token estimation and context-window capacity validation:
1. Approximate token estimation based on character and subword density heuristics:
   - General Prose: ~4.0 characters per token.
   - Code & Logs:   ~3.0 characters per token (higher density due to punctuation, hex, paths).
2. Chat message payload estimation with per-message formatting overhead.
3. Combined prompt and expected completion token calculation.
4. Context-window capacity validation, utilization ratio, and remaining headroom calculation.
5. Safe handling of empty, whitespace, and invalid inputs.

IMPORTANT DISCLAIMER:
These utilities provide approximate heuristic estimations suitable for planning,
safety bounds, and capacity checks. They are NOT a 1:1 substitute for model-specific
byte-level BPE or WordPiece tokenizers.
"""

from typing import Dict, Any, List, Optional
import math


CHARS_PER_TOKEN_PROSE: float = 4.0
CHARS_PER_TOKEN_CODE_OR_LOG: float = 3.0
MESSAGE_OVERHEAD_TOKENS: int = 4  # Standard role/delimiter token overhead per chat message
CONVERSATION_PRIME_TOKENS: int = 3  # Start/end priming overhead


def estimate_token_count(text: str, mode: str = "general") -> int:
    """
    Estimates the number of tokens in a text string using density heuristics.

    Parameters:
    -----------
    text: str
        Input string.
    mode: str
        Estimation mode: "general" (~4 chars/token) or "code_or_log" (~3 chars/token).

    Returns:
    --------
    int: Estimated token count (0 for empty or whitespace strings).
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected text to be a string, got {type(text).__name__}")

    stripped = text.strip()
    if not stripped:
        return 0

    mode_clean = mode.lower().strip()
    if mode_clean in ("code", "log", "code_or_log"):
        chars_per_token = CHARS_PER_TOKEN_CODE_OR_LOG
    elif mode_clean in ("general", "prose"):
        chars_per_token = CHARS_PER_TOKEN_PROSE
    else:
        raise ValueError(f"Unknown estimation mode '{mode}'. Choose 'general' or 'code_or_log'.")

    # Character-length heuristic bounded by word count
    char_estimate = math.ceil(len(stripped) / chars_per_token)
    word_count = len(stripped.split())
    # Subwords generally exceed whitespace-delimited words
    word_estimate = math.ceil(word_count * 1.3)

    return max(1, max(char_estimate, word_estimate))


def estimate_message_tokens(messages: List[Dict[str, str]], mode: str = "general") -> int:
    """
    Estimates token consumption for a chat message list including protocol framing overhead.

    Parameters:
    -----------
    messages: List[Dict[str, str]]
        List of message dicts containing at least 'role' and 'content'.
    mode: str
        Estimation mode ("general" or "code_or_log").

    Returns:
    --------
    int: Total estimated token count for the payload.
    """
    if not isinstance(messages, list):
        raise TypeError(f"Expected messages to be a list, got {type(messages).__name__}")

    total_tokens = CONVERSATION_PRIME_TOKENS

    for msg in messages:
        if not isinstance(msg, dict):
            raise TypeError("Each message in messages must be a dictionary.")
        content = msg.get("content", "")
        role = msg.get("role", "")

        content_tokens = estimate_token_count(content, mode=mode)
        role_tokens = estimate_token_count(role, mode="general")
        total_tokens += content_tokens + role_tokens + MESSAGE_OVERHEAD_TOKENS

    return total_tokens


def estimate_total_request_tokens(
    prompt: str,
    expected_output_tokens: int = 500,
    mode: str = "general"
) -> Dict[str, int]:
    """
    Estimates total combined request tokens (prompt tokens + expected output tokens).
    """
    if expected_output_tokens < 0:
        raise ValueError(f"expected_output_tokens cannot be negative, got {expected_output_tokens}")

    prompt_tokens = estimate_token_count(prompt, mode=mode)
    return {
        "prompt_tokens": prompt_tokens,
        "expected_output_tokens": expected_output_tokens,
        "total_estimated_tokens": prompt_tokens + expected_output_tokens
    }


def validate_context_window(
    prompt_tokens: int,
    expected_output_tokens: int,
    context_window: int
) -> Dict[str, Any]:
    """
    Validates whether a prompt and expected completion fit within the model's context capacity.

    Parameters:
    -----------
    prompt_tokens: int
        Estimated or measured input tokens.
    expected_output_tokens: int
        Tokens reserved for the generation.
    context_window: int
        Maximum context window size of the target model.

    Returns:
    --------
    Dict[str, Any]: Validation summary containing status, remaining capacity, and utilization.
    """
    if prompt_tokens < 0 or expected_output_tokens < 0 or context_window <= 0:
        raise ValueError("Token counts must be non-negative and context_window must be positive.")

    total_needed = prompt_tokens + expected_output_tokens
    is_valid = total_needed <= context_window
    remaining = max(0, context_window - total_needed)
    overflow = max(0, total_needed - context_window)
    utilization = round(total_needed / float(context_window), 4)

    warning = None
    if not is_valid:
        warning = (
            f"Context window exceeded: required {total_needed} tokens ({prompt_tokens} prompt + "
            f"{expected_output_tokens} output), but model context window is {context_window}. "
            f"Overflow by {overflow} tokens."
        )
    elif utilization > 0.90:
        warning = f"High context utilization: {utilization * 100:.1f}% of {context_window} capacity consumed."

    return {
        "is_valid": is_valid,
        "prompt_tokens": prompt_tokens,
        "expected_output_tokens": expected_output_tokens,
        "total_tokens_needed": total_needed,
        "context_window": context_window,
        "remaining_context": remaining,
        "overflow_tokens": overflow,
        "utilization_ratio": utilization,
        "warning": warning,
        "disclaimer": "Heuristic estimation; not a substitute for actual model-specific tokenizers."
    }


def calculate_remaining_context(current_tokens: int, context_window: int) -> int:
    """Calculates remaining token headroom in a context window."""
    if current_tokens < 0 or context_window <= 0:
        raise ValueError("current_tokens must be non-negative and context_window must be positive.")
    return max(0, context_window - current_tokens)
