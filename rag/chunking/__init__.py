"""rag.chunking - Reusable Text Chunking Subsystem.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- Chunk: Standardized chunk data structure with stable chunk identifiers.
- BaseChunker: Base class for chunking implementations.
- FixedSizeChunker: Fixed character or word window chunking.
- RecursiveCharacterChunker: Hierarchical separator-based chunking with language presets.
- Exceptions: ChunkingError, InvalidChunkingParameterError.
- LANGUAGE_SEPARATORS: Preset separator hierarchies for common code and document formats.
"""

from .models import Chunk, compute_chunk_id
from .base import BaseChunker, ChunkingError, InvalidChunkingParameterError
from .fixed_chunker import FixedSizeChunker
from .recursive_chunker import RecursiveCharacterChunker, LANGUAGE_SEPARATORS

__all__ = [
    "Chunk",
    "compute_chunk_id",
    "BaseChunker",
    "ChunkingError",
    "InvalidChunkingParameterError",
    "FixedSizeChunker",
    "RecursiveCharacterChunker",
    "LANGUAGE_SEPARATORS",
]
