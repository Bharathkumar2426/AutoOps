"""rag.retrieval - Information Retrieval and Search Strategies.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.3)

Provides:
- RetrievalResult, RetrievalStrategy, RetrievalQuery: Standard data structures.
- BaseRetriever: Common abstract retriever interface.
- SemanticRetriever: Dense vector similarity search with cosine distance.
- KeywordRetriever: BM25 lexical matcher preserving code identifiers and symbols.
- HybridRetriever: Reciprocal Rank Fusion (RRF) combining semantic and keyword signals.
- MetadataFilter: Robust attribute filtering with safe missing-field handling.
- BaseReranker, LexicalContextReranker, CrossEncoderReranker: Post-retrieval reordering.
- RetrievalService: Unified multi-strategy retrieval gateway.
- Exceptions: RetrievalError, InvalidQueryError, InvalidFilterError, RerankingError.
"""

from .models import RetrievalResult, RetrievalStrategy, RetrievalQuery
from .base import BaseRetriever, RetrievalError, InvalidQueryError
from .filters import MetadataFilter, InvalidFilterError
from .semantic import SemanticRetriever, compute_cosine_similarity
from .keyword import KeywordRetriever, tokenize_technical_text
from .hybrid import HybridRetriever
from .reranking import (
    BaseReranker,
    LexicalContextReranker,
    CrossEncoderReranker,
    RerankingError,
)
from .service import RetrievalService

__all__ = [
    # Models
    "RetrievalResult",
    "RetrievalStrategy",
    "RetrievalQuery",
    # Base & Exceptions
    "BaseRetriever",
    "RetrievalError",
    "InvalidQueryError",
    "InvalidFilterError",
    "RerankingError",
    # Filtering
    "MetadataFilter",
    # Retrievers
    "SemanticRetriever",
    "compute_cosine_similarity",
    "KeywordRetriever",
    "tokenize_technical_text",
    "HybridRetriever",
    # Reranking
    "BaseReranker",
    "LexicalContextReranker",
    "CrossEncoderReranker",
    # Service
    "RetrievalService",
]
