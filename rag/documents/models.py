"""models.py - Standardized Document Representation & Ingestion Models.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Provides:
- IngestionStatus: Explicit status enum (SUCCESS, SKIPPED, FAILED, EMPTY).
- DocumentMetadata: Standardized metadata schema tracking source details, hashes, and telemetry.
- Document: Uniform document abstraction preserving relationships between raw content,
  extracted text, metadata, and origin paths with deterministic identifiers.
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass, field
import hashlib
import time
import os
import enum


class IngestionStatus(str, enum.Enum):
    """Status classification of an ingested document."""
    SUCCESS = "success"
    SKIPPED = "skipped"
    FAILED = "failed"
    EMPTY = "empty"


def compute_deterministic_id(source_path: str, content: str) -> str:
    """
    Computes a deterministic, collision-resistant document ID using SHA-256
    over the canonical source identifier and content.
    """
    norm_path = os.path.normpath(source_path).replace("\\", "/")
    hasher = hashlib.sha256()
    hasher.update(norm_path.encode("utf-8"))
    hasher.update(b"::")
    hasher.update(content.encode("utf-8"))
    return f"doc_{hasher.hexdigest()[:16]}"


@dataclass
class DocumentMetadata:
    """Metadata attributes associated with an ingested document."""
    source_name: str
    source_path: str
    file_type: str
    file_extension: str
    file_size_bytes: int
    encoding: str = "utf-8"
    line_count: int = 0
    char_count: int = 0
    created_at: Optional[float] = None
    modified_at: Optional[float] = None
    checksum_sha256: Optional[str] = None
    custom: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_name": self.source_name,
            "source_path": self.source_path,
            "file_type": self.file_type,
            "file_extension": self.file_extension,
            "file_size_bytes": self.file_size_bytes,
            "encoding": self.encoding,
            "line_count": self.line_count,
            "char_count": self.char_count,
            "created_at": self.created_at,
            "modified_at": self.modified_at,
            "checksum_sha256": self.checksum_sha256,
            "custom": self.custom.copy(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentMetadata":
        custom = data.get("custom", {}).copy()
        return cls(
            source_name=data.get("source_name", ""),
            source_path=data.get("source_path", ""),
            file_type=data.get("file_type", "unknown"),
            file_extension=data.get("file_extension", ""),
            file_size_bytes=data.get("file_size_bytes", 0),
            encoding=data.get("encoding", "utf-8"),
            line_count=data.get("line_count", 0),
            char_count=data.get("char_count", 0),
            created_at=data.get("created_at"),
            modified_at=data.get("modified_at"),
            checksum_sha256=data.get("checksum_sha256"),
            custom=custom,
        )


@dataclass
class Document:
    """
    Standardized, provider-neutral document container.
    """
    document_id: str
    source_name: str
    source_path: str
    file_type: str
    extracted_text: str
    raw_text: Optional[str] = None
    metadata: DocumentMetadata = field(default_factory=lambda: DocumentMetadata("", "", "", "", 0))
    status: IngestionStatus = IngestionStatus.SUCCESS
    error_message: Optional[str] = None

    @classmethod
    def create(
        cls,
        source_path: str,
        extracted_text: str,
        file_type: str,
        raw_text: Optional[str] = None,
        metadata: Optional[DocumentMetadata] = None,
        status: IngestionStatus = IngestionStatus.SUCCESS,
        error_message: Optional[str] = None,
        document_id: Optional[str] = None
    ) -> "Document":
        """Factory method computing deterministic document_id and default metadata."""
        norm_path = os.path.normpath(source_path).replace("\\", "/")
        source_name = os.path.basename(norm_path)
        doc_id = document_id or compute_deterministic_id(norm_path, extracted_text)

        if metadata is None:
            char_cnt = len(extracted_text)
            line_cnt = len(extracted_text.splitlines()) if extracted_text else 0
            hasher = hashlib.sha256(extracted_text.encode("utf-8")).hexdigest()
            metadata = DocumentMetadata(
                source_name=source_name,
                source_path=norm_path,
                file_type=file_type,
                file_extension=os.path.splitext(source_name)[1].lower(),
                file_size_bytes=len(extracted_text.encode("utf-8")),
                line_count=line_cnt,
                char_count=char_cnt,
                checksum_sha256=hasher,
                modified_at=time.time(),
            )

        return cls(
            document_id=doc_id,
            source_name=source_name,
            source_path=norm_path,
            file_type=file_type,
            extracted_text=extracted_text,
            raw_text=raw_text,
            metadata=metadata,
            status=status,
            error_message=error_message,
        )

    @property
    def is_empty(self) -> bool:
        """Returns True if the document text is empty or whitespace-only."""
        return not bool(self.extracted_text and self.extracted_text.strip())

    @property
    def word_count(self) -> int:
        """Estimated word count of extracted text."""
        if not self.extracted_text:
            return 0
        return len(self.extracted_text.split())

    def to_dict(self) -> Dict[str, Any]:
        """Serializes document into a dictionary structure."""
        return {
            "document_id": self.document_id,
            "source_name": self.source_name,
            "source_path": self.source_path,
            "file_type": self.file_type,
            "extracted_text": self.extracted_text,
            "raw_text": self.raw_text,
            "metadata": self.metadata.to_dict(),
            "status": self.status.value,
            "error_message": self.error_message,
            "word_count": self.word_count,
        }
