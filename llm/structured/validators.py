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


def parse_json_markdown(text: str) -> Any:
    """
    Robustly extracts and parses JSON from raw text or markdown fenced code blocks.
    Handles:
    - ```json ... ```
    - ``` ... ```
    - Plain JSON object {...} or array [...]
    - Prose with embedded JSON
    """
    if not text or not text.strip():
        raise JSONParseError("Empty response text cannot be parsed as JSON.", raw_text=text)

    cleaned = text.strip()

    # 1. Check for markdown fenced code blocks
    fenced_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fenced_match:
        candidate = fenced_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise JSONParseError(f"Failed to parse JSON inside markdown fence: {exc}", raw_text=candidate)

    # 2. Try direct parsing
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 3. Find first outer curly braces or square brackets
    obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
    if obj_match:
        candidate = obj_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise JSONParseError(f"Found JSON-like block but parsing failed: {exc}", raw_text=candidate)

    raise JSONParseError(
        "Could not extract valid JSON from model response text.",
        raw_text=text
    )
