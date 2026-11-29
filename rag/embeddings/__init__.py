"""rag.embeddings - Embedding Generation Architecture.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- BaseEmbeddingModel: Abstract interface for single and batch embedding generation.
- EmbeddingResult: Standardized embedding result container.
- MockEmbeddingModel: Deterministic offline mock model for tests and local development.
- SentenceTransformerEmbeddingModel: Local neural semantic model adapter.
- Exceptions: EmbeddingError, EmbeddingDimensionMismatchError, InvalidEmbeddingVectorError.
"""

from .base import (
    BaseEmbeddingModel,
    EmbeddingResult,
    EmbeddingError,
    EmbeddingDimensionMismatchError,
    InvalidEmbeddingVectorError,
)
from .mock_embeddings import MockEmbeddingModel
from .local_embeddings import SentenceTransformerEmbeddingModel
from .factory import resolve_embedding_model

__all__ = [
    "BaseEmbeddingModel",
    "EmbeddingResult",
    "EmbeddingError",
    "EmbeddingDimensionMismatchError",
    "InvalidEmbeddingVectorError",
    "MockEmbeddingModel",
    "SentenceTransformerEmbeddingModel",
    "resolve_embedding_model",
]
