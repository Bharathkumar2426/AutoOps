"""rag.indexing - Knowledge Indexing Subsystem.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- RAGIndexingPipeline: End-to-end Document -> Chunk -> Embedding -> Vector Store pipeline.
- IndexingReport: Telemetry and execution metrics container.
"""

from .pipeline import RAGIndexingPipeline
from .report import IndexingReport

__all__ = [
    "RAGIndexingPipeline",
    "IndexingReport",
]
