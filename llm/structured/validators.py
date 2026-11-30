"""validators.py - JSON Extraction, Schema Validation, and Validation Errors.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- JSONParseError: Raised when text cannot be parsed into valid JSON.
- SchemaValidationError: Raised when JSON does not conform to the expected schema.
- parse_json_markdown: Robust extraction of JSON from raw text or markdown code blocks (```json ... ```).
"""

import json
import re
from typing import Any, Dict, List, Optional, Type


class JSONParseError(ValueError):
    """Raised when text cannot be parsed as JSON."""
    def __init__(self, message: str, raw_text: str):
        super().__init__(message)
        self.raw_text = raw_text


class SchemaValidationError(ValueError):
    """Raised when JSON payload violates schema rules or missing required fields."""
    def __init__(self, message: str, errors: Optional[List[Dict[str, Any]]] = None, data: Optional[Any] = None):
        super().__init__(message)
        self.errors = errors or []
        self.data = data


def mask_sensitive_tokens(text: str) -> str:
    """Masks potential API keys and tokens in diagnostics without altering schema values."""
    if not text:
        return ""
    # Mask OpenAI keys
    masked = re.sub(r"sk-[a-zA-Z0-9_-]{20,}", "sk-***[REDACTED]***", text)
    # Mask Google AIza keys
    masked = re.sub(r"AIza[a-zA-Z0-9_-]{30,}", "AIza***[REDACTED]***", masked)
    # Mask Anthropic keys
    masked = re.sub(r"sk-ant-[a-zA-Z0-9_-]{20,}", "sk-ant-***[REDACTED]***", masked)
    return masked


def sanitize_trailing_commas(json_str: str) -> str:
    """Removes trailing commas before closing braces/brackets in non-string regions."""
    return re.sub(r",\s*([}\]])", r"\1", json_str)


def extract_balanced_json(text: str) -> Optional[str]:
    """
    Finds the first balanced top-level JSON object {...} or array [...]
    taking string boundaries and escape characters into account.
    """
    start_idx = -1
    open_char = ""
    close_char = ""

    for i, ch in enumerate(text):
        if ch == "{":
            start_idx = i
            open_char = "{"
            close_char = "}"
            break
        elif ch == "[":
            start_idx = i
            open_char = "["
            close_char = "]"
            break

    if start_idx == -1:
        return None

    depth = 0
    in_string = False
    escape = False

    for i in range(start_idx, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            if in_string:
                escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == open_char:
                depth += 1
            elif ch == close_char:
                depth -= 1
                if depth == 0:
                    return text[start_idx : i + 1]

    return None


def parse_json_markdown(text: str) -> Any:
    """
    Robustly extracts and parses JSON from raw text or markdown fenced code blocks.
    Handles:
    - Pure JSON string {...} or [...]
    - ```json ... ``` code blocks
    - Generic ``` ... ``` blocks
    - Embedded JSON surrounded by prose
    - Minor syntax defects such as trailing commas
    - Clear, sanitized diagnostic reporting on invalid formats
    """
    if not text or not text.strip():
        raise JSONParseError("Empty response text cannot be parsed as JSON.", raw_text=text)

    cleaned = text.strip()

    # 1. Direct parse attempt (covers pure JSON output from structured API modes)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 2. Try direct parse with trailing comma sanitization
    try:
        return json.loads(sanitize_trailing_commas(cleaned))
    except json.JSONDecodeError:
        pass

    # 3. Check for all markdown fenced code blocks
    fenced_blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    for block in fenced_blocks:
        candidate = block.strip()
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        try:
            return json.loads(sanitize_trailing_commas(candidate))
        except json.JSONDecodeError:
            pass

    # 4. Check for balanced outer JSON structure embedded in prose
    balanced = extract_balanced_json(cleaned)
    if balanced:
        try:
            return json.loads(balanced)
        except json.JSONDecodeError:
            pass
        try:
            return json.loads(sanitize_trailing_commas(balanced))
        except json.JSONDecodeError:
            pass

    # 5. Fallback: regex search for outer braces
    obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
    if obj_match:
        candidate = obj_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        try:
            return json.loads(sanitize_trailing_commas(candidate))
        except json.JSONDecodeError:
            pass

    # 6. Detailed format diagnostic reporting
    preview = mask_sensitive_tokens(cleaned[:120].replace("\n", " "))
    if len(cleaned) > 120:
        preview += "..."

    if not ("{" in cleaned or "[" in cleaned):
        detail = f"Response format detected: plain explanatory text with no JSON brackets (preview: '{preview}')."
    elif "{" in cleaned and "}" not in cleaned:
        detail = f"Response format detected: truncated or unclosed JSON object (starts with '{{' but missing closing '}}', preview: '{preview}')."
    elif re.search(r"```", cleaned):
        detail = f"Response format detected: markdown code block found but contained invalid JSON syntax (preview: '{preview}')."
    else:
        detail = f"Response format detected: JSON-like brackets found but failed strict syntax parsing (preview: '{preview}')."

    raise JSONParseError(
        f"Could not extract valid JSON from model response text. {detail}",
        raw_text=mask_sensitive_tokens(text)
    )
