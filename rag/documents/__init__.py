"""rag.documents - Document Models, Metadata Schemas, and Preprocessors.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)
"""

from .models import (
    IngestionStatus,
    DocumentMetadata,
    Document,
    compute_deterministic_id,
)

from .preprocessor import (
    TextPreprocessor,
)

__all__ = [
    "IngestionStatus",
    "DocumentMetadata",
    "Document",
    "compute_deterministic_id",
    "TextPreprocessor",
]
