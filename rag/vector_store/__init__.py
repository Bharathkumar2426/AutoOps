"""rag.vector_store - Vector Storage and Indexing Subsystem.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- VectorRecord: Standard vector record data structure with metadata.
- BaseVectorStore: Abstract base class for vector stores with dimension validation.
- InMemoryVectorStore: High-performance in-memory vector storage with file persistence.
- Exceptions: VectorStoreError, VectorDimensionMismatchError, InvalidVectorError,
  DuplicateRecordError, RecordNotFoundError.
"""

from .base import (
    VectorRecord,
    BaseVectorStore,
    VectorStoreError,
    VectorDimensionMismatchError,
    InvalidVectorError,
    DuplicateRecordError,
    RecordNotFoundError,
)
from .memory_store import InMemoryVectorStore

__all__ = [
    "VectorRecord",
    "BaseVectorStore",
    "VectorStoreError",
    "VectorDimensionMismatchError",
    "InvalidVectorError",
    "DuplicateRecordError",
    "RecordNotFoundError",
    "InMemoryVectorStore",
]
