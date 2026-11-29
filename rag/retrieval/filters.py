"""filters.py - Metadata Filtering Engine for Retrieval.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.3)

Provides:
- MetadataFilter: Validates filter criteria and tests chunk/document metadata
  against single or multiple filtering constraints (exact value, set membership,
  nested custom attributes) with safe missing-field handling.
- InvalidFilterError: Domain exception for malformed filter conditions.
"""

from typing import Dict, Any, Optional, Union, List
import os


class InvalidFilterError(ValueError):
    """Raised when a filter definition is malformed or invalid."""
    pass


class MetadataFilter:
    """
    Evaluator for metadata filtering constraints against knowledge records.
    
    Supports:
    - Exact equality: `{"file_type": "python"}`
    - Multiple values (IN): `{"file_type": ["python", "log"]}`
    - Nested custom fields: `{"custom.category": "security"}` or direct `{"category": "security"}`
    - Safe evaluation: missing metadata fields safely evaluate to False.
    """

    @classmethod
    def validate_filters(cls, filters: Optional[Dict[str, Any]]) -> None:
        """
        Validates filter dictionary schema.
        
        Raises:
            InvalidFilterError: If filters is not a dict or contains invalid keys.
        """
        if filters is None:
            return

        if not isinstance(filters, dict):
            raise InvalidFilterError(
                f"Filters must be a dictionary, got: {type(filters).__name__}"
            )

        for key, value in filters.items():
            if not isinstance(key, str) or not key.strip():
                raise InvalidFilterError(
                    f"Filter key must be a non-empty string, got: {repr(key)}"
                )
            if value is None:
                raise InvalidFilterError(
                    f"Filter value for key '{key}' cannot be None"
                )

    @classmethod
    def matches(
        cls,
        metadata: Dict[str, Any],
        filters: Optional[Dict[str, Any]],
        document_id: Optional[str] = None,
        source_path: Optional[str] = None,
    ) -> bool:
        """
        Evaluates whether a candidate record matches all filter conditions.
        
        Returns True if filters is None or empty.
        Returns False if any condition fails or if a required field is missing.
        """
        if not filters:
            return True

        cls.validate_filters(filters)

        for key, expected in filters.items():
            actual = cls._resolve_field(metadata, key, document_id, source_path)
            if actual is None:
                # Required filter field is missing
                return False

            if not cls._evaluate_condition(actual, expected):
                return False

        return True

    @classmethod
    def _resolve_field(
        cls,
        metadata: Dict[str, Any],
        key: str,
        document_id: Optional[str] = None,
        source_path: Optional[str] = None,
    ) -> Any:
        """Resolves field value from top-level attributes, metadata, or custom nested metadata."""
        # Check standard document attributes
        if key == "document_id":
            return document_id if document_id is not None else metadata.get("document_id")
        if key == "source_path":
            return source_path if source_path is not None else metadata.get("source_path")
        if key == "source_name":
            if "source_name" in metadata:
                return metadata["source_name"]
            path = source_path or metadata.get("source_path")
            return os.path.basename(path) if path else None

        # Enhanced resolution for file_type / language (supports "python", ".py", "text/x-source-code", etc.)
        if key in ("file_type", "language"):
            ft = metadata.get("file_type")
            custom_d = metadata.get("custom", {})
            lang = custom_d.get("language") if isinstance(custom_d, dict) else metadata.get("language")
            ext = metadata.get("file_extension", "").lstrip(".")
            candidates = [v for v in (ft, lang, ext) if v]
            if candidates:
                return candidates

        # Check nested custom dot notation, e.g. "custom.service"
        if key.startswith("custom."):
            custom_key = key.split(".", 1)[1]
            custom_dict = metadata.get("custom", {})
            return custom_dict.get(custom_key) if isinstance(custom_dict, dict) else None

        # Check direct metadata key
        if key in metadata:
            return metadata[key]

        # Check inside custom dict if present
        custom_dict = metadata.get("custom")
        if isinstance(custom_dict, dict) and key in custom_dict:
            return custom_dict[key]

        return None

    @classmethod
    def _evaluate_condition(cls, actual: Any, expected: Any) -> bool:
        """Evaluates whether actual metadata value satisfies the expected condition."""
        # If actual is a list of candidate values (e.g. from file_type/language resolution)
        if isinstance(actual, (list, tuple, set)) and not isinstance(expected, (list, tuple, set)):
            return any(cls._evaluate_single(item, expected) for item in actual)
        elif isinstance(actual, (list, tuple, set)) and isinstance(expected, (list, tuple, set)):
            return any(cls._evaluate_single(item, exp_item) for item in actual for exp_item in expected)

        return cls._evaluate_single(actual, expected)

    @classmethod
    def _evaluate_single(cls, actual: Any, expected: Any) -> bool:
        """Evaluates single attribute against expected value."""
        if isinstance(expected, (list, tuple, set)):
            if isinstance(actual, str):
                actual_lower = actual.lower()
                return any(actual_lower == str(exp).lower() for exp in expected)
            return actual in expected

        if isinstance(actual, str) and isinstance(expected, str):
            act_l = actual.lower()
            exp_l = expected.lower()
            # Direct match, or substring match e.g. 'python' in 'text/x-python'
            return act_l == exp_l or exp_l in act_l or act_l in exp_l

        return actual == expected
