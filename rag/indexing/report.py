"""report.py - Telemetry and Execution Summary for Indexing.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- IndexingReport: Summary container tracking document and chunk indexing statistics,
  vector storage counts, timings, and error isolation logs.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import time


@dataclass
class IndexingReport:
    """Execution metrics and status report for knowledge indexing."""
    total_documents: int = 0
    successful_documents: int = 0
    failed_documents: int = 0
    skipped_documents: int = 0
    total_chunks: int = 0
    total_vectors_stored: int = 0
    errors: List[Dict[str, Any]] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None

    def mark_complete(self) -> None:
        """Records end time of indexing execution."""
        if self.end_time is None:
            self.end_time = time.time()

    @property
    def duration_seconds(self) -> float:
        """Total execution duration in seconds."""
        end = self.end_time or time.time()
        return round(end - self.start_time, 4)

    @property
    def is_success(self) -> bool:
        """Returns True if no documents failed."""
        return self.failed_documents == 0

    def add_error(self, document_id: str, error_message: str, stage: str = "indexing") -> None:
        """Records an isolated error for a specific document."""
        self.errors.append({
            "document_id": document_id,
            "stage": stage,
            "error": error_message,
            "timestamp": time.time(),
        })
        self.failed_documents += 1

    def to_dict(self) -> Dict[str, Any]:
        """Serializes report into a dictionary."""
        return {
            "total_documents": self.total_documents,
            "successful_documents": self.successful_documents,
            "failed_documents": self.failed_documents,
            "skipped_documents": self.skipped_documents,
            "total_chunks": self.total_chunks,
            "total_vectors_stored": self.total_vectors_stored,
            "duration_seconds": self.duration_seconds,
            "is_success": self.is_success,
            "error_count": len(self.errors),
            "errors": self.errors.copy(),
        }

    def summary(self) -> str:
        """Returns human-readable execution summary."""
        return (
            f"Indexing Summary: {self.successful_documents}/{self.total_documents} documents indexed "
            f"({self.skipped_documents} skipped, {self.failed_documents} failed). "
            f"Generated {self.total_chunks} chunks -> {self.total_vectors_stored} vectors stored "
            f"in {self.duration_seconds}s."
        )
