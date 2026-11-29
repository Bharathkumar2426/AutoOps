"""base.py - Base Information Retriever Interface.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.3)

Provides:
- BaseRetriever: Common abstract interface for all retrieval strategies (Semantic, Keyword, Hybrid).
- RetrievalError, InvalidQueryError: Domain exceptions for retrieval operations.
"""

from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod

from rag.retrieval.models import RetrievalResult, RetrievalStrategy
from rag.retrieval.filters import MetadataFilter, InvalidFilterError


class RetrievalError(Exception):
    """Base exception for retrieval system errors."""
    pass


class InvalidQueryError(RetrievalError, ValueError):
    """Raised when a search query is malformed, empty, or invalid."""
    pass


class BaseRetriever(ABC):
    """
    Abstract base retriever establishing the unified search contract.
    """

    def _validate_query(self, query: str, top_k: int) -> str:
        """Validates query text and top_k parameters."""
        if not isinstance(query, str) or not query.strip():
            raise InvalidQueryError("Search query must be a non-empty string.")
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got: {top_k}")
        return query.strip()

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
    ) -> List[RetrievalResult]:
        """
        Executes retrieval for the given query, applying optional filters,
        score thresholds, and top_k truncation.
        """
        pass
