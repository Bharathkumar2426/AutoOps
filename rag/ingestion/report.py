"""report.py - Ingestion Execution Report and Batch Metrics.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Provides:
- IngestionReport: Encapsulates metrics, extracted documents, skipped items, and failure logs.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import time

from ..documents.models import Document, IngestionStatus


@dataclass
class IngestionReport:
    """Summary metrics and document collection produced by an ingestion run."""
    total_files_discovered: int = 0
    total_documents_ingested: int = 0
    successful_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    empty_count: int = 0
    elapsed_seconds: float = 0.0
    documents: List[Document] = field(default_factory=list)
    skipped_files: List[Dict[str, str]] = field(default_factory=list)
    failed_files: List[Dict[str, str]] = field(default_factory=list)

    def add_document(self, doc: Document):
        """Records a document and increments appropriate category counts."""
        self.documents.append(doc)
        self.total_documents_ingested += 1

        if doc.status == IngestionStatus.SUCCESS:
            self.successful_count += 1
        elif doc.status == IngestionStatus.EMPTY:
            self.empty_count += 1
            self.successful_count += 1  # Empty files are safely processed
        elif doc.status == IngestionStatus.SKIPPED:
            self.skipped_count += 1
            self.skipped_files.append({"path": doc.source_path, "reason": doc.error_message or "Skipped"})
        elif doc.status == IngestionStatus.FAILED:
            self.failed_count += 1
            self.failed_files.append({"path": doc.source_path, "reason": doc.error_message or "Failed"})

    def add_skipped(self, path: str, reason: str):
        self.skipped_count += 1
        self.skipped_files.append({"path": path, "reason": reason})

    def add_failed(self, path: str, reason: str):
        self.failed_count += 1
        self.failed_files.append({"path": path, "reason": reason})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_files_discovered": self.total_files_discovered,
            "total_documents_ingested": self.total_documents_ingested,
            "successful_count": self.successful_count,
            "skipped_count": self.skipped_count,
            "failed_count": self.failed_count,
            "empty_count": self.empty_count,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "documents_count": len(self.documents),
            "skipped_files": self.skipped_files,
            "failed_files": self.failed_files,
        }

    def summary(self) -> str:
        return (
            f"IngestionReport: {self.successful_count} succeeded, "
            f"{self.empty_count} empty, {self.skipped_count} skipped, "
            f"{self.failed_count} failed out of {self.total_files_discovered} discovered files "
            f"in {self.elapsed_seconds:.3f}s"
        )
