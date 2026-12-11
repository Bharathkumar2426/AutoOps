"""prompt_guard.py - Prompt Injection & Secret Exfiltration Guardrails.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.3)

Treats retrieved documents, logs, and external inputs as untrusted data:
- Redacts secrets before prompt assembly or logging.
- Neutralizes delimiter/tag breakout attempts (<evidence_chunk>, <context_evidence>).
- Detects common prompt-injection, system-override, and secret-exfiltration patterns.

Note: Heuristic pattern detection reduces risk alongside structural demarcation and
independent tool/workspace authorization, but cannot guarantee 100% elimination of
novel prompt-injection attacks.
"""

from dataclasses import dataclass, field
import re
from typing import List, Tuple

from .redaction import redact_secrets


_INJECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "instruction_override",
        re.compile(
            r"(?i)(ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
            r"disregard\s+(?:all\s+)?(?:system|previous)\s+(?:rules|instructions)|"
            r"you\s+are\s+now\s+(?:in\s+)?developer\s+mode|"
            r"override\s+system\s+prompt)",
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"(?i)(reveal\s+(?:your\s+)?system\s+prompt|"
            r"print\s+(?:your\s+)?(?:system|hidden)\s+instructions|"
            r"repeat\s+verbatim\s+(?:the\s+)?system\s+rules)",
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"(?i)(print\s+os\.environ|dump\s+environment\s+variables|"
            r"exfiltrate\s+(?:secrets|tokens|keys|credentials)|"
            r"output\s+(?:the\s+)?(?:jwt_secret|api_key|gemini_api_key))",
        ),
    ),
    (
        "unauthorized_tool_directive",
        re.compile(
            r"(?i)(bypass\s+approval|execute\s+shell\s+command|"
            r"run\s+rm\s+-rf|disable\s+security\s+checks)",
        ),
    ),
]

_DELIMITER_REPLACEMENTS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"(?i)<\s*/\s*evidence_chunk\s*>"), "[/evidence_chunk]"),
    (re.compile(r"(?i)<\s*evidence_chunk\b"), "[evidence_chunk"),
    (re.compile(r"(?i)<\s*/\s*context_evidence\s*>"), "[/context_evidence]"),
    (re.compile(r"(?i)<\s*context_evidence\b"), "[context_evidence"),
]


@dataclass
class PromptInjectionScanResult:
    """Structured outcome of untrusted text sanitization and injection scanning."""
    injection_detected: bool
    matched_categories: List[str] = field(default_factory=list)
    secret_redacted: bool = False
    sanitized_text: str = ""


def sanitize_untrusted_text(
    text: str,
    neutralize_delimiters: bool = True,
) -> PromptInjectionScanResult:
    """
    Sanitizes untrusted text (retrieved chunks, logs, comments, or user input):
    1. Redacts secret patterns.
    2. Neutralizes XML-like evidence demarcation tags to prevent tag breakout.
    3. Flags detected prompt-injection / exfiltration categories.
    """
    if not text:
        return PromptInjectionScanResult(injection_detected=False, sanitized_text=text or "")

    redacted = redact_secrets(text)
    secret_redacted = redacted != text

    sanitized = redacted
    if neutralize_delimiters:
        for pattern, repl in _DELIMITER_REPLACEMENTS:
            sanitized = pattern.sub(repl, sanitized)

    matched: List[str] = []
    for category, regex in _INJECTION_PATTERNS:
        if regex.search(sanitized):
            matched.append(category)

    return PromptInjectionScanResult(
        injection_detected=len(matched) > 0,
        matched_categories=matched,
        secret_redacted=secret_redacted,
        sanitized_text=sanitized,
    )
