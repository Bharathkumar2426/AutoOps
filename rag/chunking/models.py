"""models.py - Standardized Chunk Representation.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- Chunk: Immutable or semi-structured representation of a document chunk,
  preserving source relationships, character offsets, token counts, and metadata.
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass, field
import hashlib
import os


def compute_chunk_id(document_id: str, chunk_index: int, text: str) -> str:
    """
    Computes a deterministic, stable chunk identifier based on document_id,
    index, and text content hash.
    """
    hasher = hashlib.sha256()
    hasher.update(document_id.encode("utf-8"))
    hasher.update(f":{chunk_index:04d}:".encode("utf-8"))
    hasher.update(text.encode("utf-8"))
    text_digest = hasher.hexdigest()[:8]
    return f"{document_id}_chunk_{chunk_index:04d}_{text_digest}"


@dataclass
class Chunk:
    """
    Uniform representation of a text chunk derived from a parent Document.
    """
    chunk_id: str
    document_id: str
    text: str
    chunk_index: int
    total_chunks: int
    start_char: int
    end_char: int
    token_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_path: str = ""

    @classmethod
    def create(
        cls,
        document_id: str,
        text: str,
        chunk_index: int,
        total_chunks: int = 1,
        start_char: int = 0,
        end_char: Optional[int] = None,
        token_count: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
        source_path: str = "",
        chunk_id: Optional[str] = None,
    ) -> "Chunk":
        """Factory method for constructing a Chunk with defaults and stable ID."""
        actual_end_char = end_char if end_char is not None else start_char + len(text)
        actual_token_count = token_count if token_count is not None else len(text.split())
        actual_meta = (metadata or {}).copy()
        
        cid = chunk_id or compute_chunk_id(document_id, chunk_index, text)
        return cls(
            chunk_id=cid,
            document_id=document_id,
            text=text,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            start_char=start_char,
            end_char=actual_end_char,
            token_count=actual_token_count,
            metadata=actual_meta,
            source_path=source_path,
        )

    @property
    def char_count(self) -> int:
        """Total characters in the chunk text."""
        return len(self.text)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes chunk into a dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "token_count": self.token_count,
            "metadata": self.metadata.copy(),
            "source_path": self.source_path,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Chunk":
        """Reconstructs a Chunk instance from a dictionary."""
        return cls(
            chunk_id=data["chunk_id"],
            document_id=data["document_id"],
            text=data["text"],
            chunk_index=data.get("chunk_index", 0),
            total_chunks=data.get("total_chunks", 1),
            start_char=data.get("start_char", 0),
            end_char=data.get("end_char", len(data["text"])),
            token_count=data.get("token_count", len(data["text"].split())),
            metadata=data.get("metadata", {}).copy(),
            source_path=data.get("source_path", ""),
        )
