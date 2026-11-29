"""base.py - Base Text Chunker Interface and Validation.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- BaseChunker: Abstract base class enforcing parameter validation, empty/short text
  handling, metadata propagation, and consistent Chunk generation.
- ChunkingError, InvalidChunkingParameterError: Domain exceptions.
"""

from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
import os

from rag.documents.models import Document
from rag.chunking.models import Chunk


class ChunkingError(Exception):
    """Base exception for chunking failures."""
    pass


class InvalidChunkingParameterError(ChunkingError, ValueError):
    """Raised when chunking parameters violate constraints."""
    pass


class BaseChunker(ABC):
    """
    Abstract base class for all text chunkers.
    
    Validates:
    - chunk_size > 0
    - 0 <= chunk_overlap < chunk_size
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        """Validates chunk size and overlap constraints."""
        if not isinstance(self.chunk_size, int) or self.chunk_size <= 0:
            raise InvalidChunkingParameterError(
                f"chunk_size must be a positive integer, got: {self.chunk_size}"
            )
        if not isinstance(self.chunk_overlap, int) or self.chunk_overlap < 0:
            raise InvalidChunkingParameterError(
                f"chunk_overlap must be a non-negative integer, got: {self.chunk_overlap}"
            )
        if self.chunk_overlap >= self.chunk_size:
            raise InvalidChunkingParameterError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly less than "
                f"chunk_size ({self.chunk_size})"
            )

    @abstractmethod
    def split_text(
        self,
        text: str,
        document_id: Optional[str] = None,
        source_path: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Chunk]:
        """
        Splits raw or extracted text into a sequence of Chunk objects.
        """
        pass

    def split_document(self, document: Document) -> List[Chunk]:
        """
        Splits a Document into chunks, inheriting its metadata, source path,
        and document_id.
        """
        if document.is_empty:
            return []

        # Merge base document metadata
        meta = document.metadata.to_dict()
        meta["file_type"] = document.file_type
        meta["source_name"] = document.source_name

        return self.split_text(
            text=document.extracted_text,
            document_id=document.document_id,
            source_path=document.source_path,
            metadata=meta,
        )
