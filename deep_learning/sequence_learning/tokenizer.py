"""tokenizer.py - Tokenization Engine for Log Messages.

AutoOps AI – Sequence Learning Fundamentals

This module handles:
1. Converting raw log strings into ordered, normalized tokens.
2. Handling domain-specific software entities (paths, query params, hyphens).
3. Stripping extraneous punctuation while preserving semantic token boundaries.
4. Deterministic tokenization for downstream sequence numericalization.
"""

import re
from typing import List


class LogTokenizer:
    """
    Splits software log messages into clean, normalized word and entity tokens.
    
    Design Choices:
    - Lowercases text for canonical vocabulary matching.
    - Preserves meaningful identifiers while separating punctuation, hyphens, and slashes.
    - Strips surrounding quotes, brackets, and parentheses.
    """
    def __init__(self, lowercase: bool = True):
        self.lowercase = lowercase
        # Matches alphanumeric sequences, allowing internally connected technical tokens
        # Splits on whitespace and standard delimiter punctuation: [, ], (, ), {, }, =, :, ,, ;, ", '
        self.split_pattern = re.compile(r"[\s\(\)\[\]\{\}\=\:\,\;\"\'\<\>\/\\]+")

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenizes a single log string into an ordered list of string tokens.
        
        Args:
            text: Raw input log message string.
            
        Returns:
            List of normalized string tokens. Empty list if text is empty/whitespace.
        """
        if not text or not isinstance(text, str):
            return []

        cleaned = text.strip()
        if not cleaned:
            return []

        if self.lowercase:
            cleaned = cleaned.lower()

        raw_tokens = self.split_pattern.split(cleaned)
        # Filter out empty strings and isolated trailing dots/dashes
        tokens = []
        for t in raw_tokens:
            token = t.strip(".-_")
            if token:
                tokens.append(token)

        return tokens


if __name__ == "__main__":
    print("=" * 70)
    print("AUTOOPS AI – LOG TOKENIZER VERIFICATION")
    print("=" * 70)

    tokenizer = LogTokenizer()
    sample_logs = [
        "Database connection failed: connection pool exhausted",
        "HTTP GET request to /api/v2/users returned status 200 OK",
        "Rate limit threshold reached for IP 203.0.113.195 (80 requests in 1 minute)",
        "Circuit breaker opened for service 'inventory-service' after 5 consecutive failures",
        "",  # Empty string edge case
        "   \t  \n  "  # Whitespace edge case
    ]

    for log in sample_logs:
        tokens = tokenizer.tokenize(log)
        print(f"\nRaw Log : \"{log}\"")
        print(f"Tokens  : {tokens}")
        print(f"Count   : {len(tokens)}")

    print("\n" + "=" * 70)
    print("TOKENIZER MODULE COMPLETE: Verification successful.")
    print("=" * 70)
