"""rag.ingestion - Knowledge Ingestion Pipeline, Security Boundaries, and Reports.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)
"""

from .security import (
    SecurityValidator,
    SecurityValidationError,
    DEFAULT_IGNORED_DIRECTORIES,
    DEFAULT_SECRET_PATTERNS,
)

from .report import (
    IngestionReport,
)

from .pipeline import (
    KnowledgeIngestionPipeline,
)

__all__ = [
    "SecurityValidator",
    "SecurityValidationError",
    "DEFAULT_IGNORED_DIRECTORIES",
    "DEFAULT_SECRET_PATTERNS",
    "IngestionReport",
    "KnowledgeIngestionPipeline",
]
