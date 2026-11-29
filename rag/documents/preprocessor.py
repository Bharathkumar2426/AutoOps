"""preprocessor.py - Safe, Non-Destructive Text Preprocessing.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Provides:
- TextPreprocessor: Preprocesses ingested content without destroying technical artifacts:
  * Normalizes line endings (CRLF -> LF).
  * Trims trailing line whitespace without modifying code indentation.
  * Collapses excessive blank lines (>2 to 2) while preserving paragraph and block boundaries.
  * Preserves leading whitespace, indentation, comments, and symbols required for code and configs.
"""

import re
from typing import Optional


class TextPreprocessor:
    """
    Safe, non-destructive text preprocessor for engineering knowledge sources.
    """

    @staticmethod
    def normalize_line_endings(text: str) -> str:
        """Converts CRLF and CR line endings to standard LF."""
        if not text:
            return ""
        return text.replace("\r\n", "\n").replace("\r", "\n")

    @classmethod
    def clean_whitespace(cls, text: str, preserve_code_structure: bool = True) -> str:
        """
        Cleans unnecessary whitespace while preserving code indentation and structure.

        Args:
            text: Raw input text string.
            preserve_code_structure: When True, preserves leading indentation on lines.
        """
        if not text:
            return ""

        # 1. Normalize line endings first
        normalized = cls.normalize_line_endings(text)

        # 2. Process line by line
        lines = normalized.split("\n")
        cleaned_lines = []
        for line in lines:
            if preserve_code_structure:
                # Strip trailing whitespace only, preserving leading indentation
                cleaned_lines.append(line.rstrip())
            else:
                # Strip both leading and trailing whitespace
                cleaned_lines.append(line.strip())

        reconstructed = "\n".join(cleaned_lines)

        # 3. Collapse 3 or more consecutive newlines to 2 (paragraph spacing)
        collapsed = re.sub(r"\n{3,}", "\n\n", reconstructed)

        # 4. Strip outer leading/trailing empty lines
        return collapsed.strip()

    @classmethod
    def process(cls, text: str, preserve_code_structure: bool = True) -> str:
        """Complete preprocessing pipeline entry point."""
        return cls.clean_whitespace(text, preserve_code_structure=preserve_code_structure)

    @staticmethod
    def is_empty_or_whitespace(text: Optional[str]) -> bool:
        """Checks if a string is None, empty, or consists solely of whitespace."""
        return text is None or not text.strip()
