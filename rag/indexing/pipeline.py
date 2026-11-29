"""pipeline.py - Integrated Knowledge Indexing Pipeline.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Provides:
- RAGIndexingPipeline: Coordinates the flow from Document -> Chunking -> Embedding -> Vector Store,
  with per-document error isolation, telemetry tracking, and batch processing.
"""

from typing import List, Dict, Any, Optional
import time

from rag.documents.models import Document
from rag.chunking.base import BaseChunker, ChunkingError
from rag.chunking.fixed_chunker import FixedSizeChunker
from rag.chunking.recursive_chunker import RecursiveCharacterChunker
from rag.chunking.models import Chunk
from rag.embeddings.base import BaseEmbeddingModel, EmbeddingError
from rag.embeddings.mock_embeddings import MockEmbeddingModel
from rag.vector_store.base import BaseVectorStore, VectorRecord, VectorStoreError
from rag.vector_store.memory_store import InMemoryVectorStore
from rag.config import RAGConfig, ChunkingStrategy
from rag.indexing.report import IndexingReport


class RAGIndexingPipeline:
    """
    Unified knowledge indexing pipeline.
    
    Transforms ingested Document instances into Chunk objects, computes vector embeddings,
    and indexes them into a BaseVectorStore.
    """

    def __init__(
        self,
        chunker: BaseChunker,
        embedding_model: BaseEmbeddingModel,
        vector_store: BaseVectorStore,
    ) -> None:
        if embedding_model.dimension != vector_store.dimension:
            raise ValueError(
                f"Embedding model dimension ({embedding_model.dimension}) must match "
                f"vector store dimension ({vector_store.dimension})"
            )
        self.chunker = chunker
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    @classmethod
    def from_config(cls, config: Optional[RAGConfig] = None) -> "RAGIndexingPipeline":
        """Constructs an indexing pipeline directly from a RAGConfig object."""
        cfg = config or RAGConfig()

        # Build chunker
        if cfg.chunking.strategy == ChunkingStrategy.FIXED:
            chunker: BaseChunker = FixedSizeChunker(
                chunk_size=cfg.chunking.chunk_size,
                chunk_overlap=cfg.chunking.chunk_overlap,
                mode=cfg.chunking.mode,
            )
        else:
            chunker = RecursiveCharacterChunker(
                chunk_size=cfg.chunking.chunk_size,
                chunk_overlap=cfg.chunking.chunk_overlap,
                separators=cfg.chunking.separators,
                language=cfg.chunking.language,
                keep_separators=cfg.chunking.keep_separators,
            )

        # Build embedding model
        embedding_model = MockEmbeddingModel(
            dimension=cfg.embedding.dimension,
            model_name=cfg.embedding.model_name,
            normalize=cfg.embedding.normalize,
            seed=cfg.embedding.seed,
        )

        # Build vector store
        vector_store = InMemoryVectorStore(
            dimension=cfg.vector_store.dimension,
            on_duplicate=cfg.vector_store.on_duplicate,
            persist_path=cfg.vector_store.persist_path,
        )

        return cls(
            chunker=chunker,
            embedding_model=embedding_model,
            vector_store=vector_store,
        )

    def index_document(self, document: Document, report: Optional[IndexingReport] = None) -> IndexingReport:
        """
        Indexes a single Document with error isolation.
        """
        rep = report or IndexingReport()
        rep.total_documents += 1

        if document.is_empty:
            rep.skipped_documents += 1
            return rep

        try:
            # Stage 1: Chunking
            chunks = self.chunker.split_document(document)
            if not chunks:
                rep.skipped_documents += 1
                return rep

            rep.total_chunks += len(chunks)

            # Stage 2: Embedding Generation
            texts = [c.text for c in chunks]
            vectors = self.embedding_model.embed_batch(texts)

            # Stage 3: Vector Storage
            records: List[VectorRecord] = []
            for c, vec in zip(chunks, vectors):
                rec = VectorRecord(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    vector=vec,
                    text=c.text,
                    metadata=c.metadata,
                )
                records.append(rec)

            added = self.vector_store.add_batch(records)
            rep.total_vectors_stored += added
            rep.successful_documents += 1

        except (ChunkingError, EmbeddingError, VectorStoreError, ValueError) as e:
            rep.add_error(document.document_id, str(e), stage="indexing")
        except Exception as e:
            rep.add_error(document.document_id, f"Unexpected error: {e}", stage="indexing")

        return rep

    def index_documents(self, documents: List[Document]) -> IndexingReport:
        """
        Indexes a list of documents in batch mode with error isolation.
        """
        report = IndexingReport()
        for doc in documents:
            self.index_document(doc, report=report)
        report.mark_complete()
        return report
