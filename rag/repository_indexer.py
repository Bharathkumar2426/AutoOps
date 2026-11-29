"""repository_indexer.py - Safe Real Repository Knowledge Ingestion and Indexing.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphase 7.5)

Provides:
- RepositoryIndexer: Controlled, safety-bounded repository indexer that ingests project
  source code, configuration, markdown docs, and logs while strictly preventing filesystem
  traversal escapes, ignoring credentials/secrets, and avoiding full-system root indexing.
- IndexingSummary: Telemetry container detailing indexed files, chunks, vector counts,
  and storage persistence paths.
"""

from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass, field
import os
import time

from rag.ingestion.pipeline import KnowledgeIngestionPipeline
from rag.ingestion.security import SecurityValidator, SecurityValidationError
from rag.chunking.recursive_chunker import RecursiveCharacterChunker
from rag.chunking.base import BaseChunker
from rag.embeddings.base import BaseEmbeddingModel
from rag.embeddings.mock_embeddings import MockEmbeddingModel
from rag.vector_store.base import BaseVectorStore
from rag.vector_store.memory_store import InMemoryVectorStore
from rag.indexing.pipeline import RAGIndexingPipeline
from rag.retrieval.service import RetrievalService


@dataclass
class IndexingSummary:
    """Telemetry report for a repository indexing operation."""
    directory_path: str
    documents_scanned: int = 0
    documents_ingested: int = 0
    documents_skipped: int = 0
    total_chunks: int = 0
    total_vectors_stored: int = 0
    persist_path: Optional[str] = None
    duration_seconds: float = 0.0
    is_success: bool = True
    errors: List[str] = field(default_factory=list)

    def summary(self) -> str:
        """Returns human-readable execution summary."""
        status = "SUCCESS" if self.is_success else "COMPLETED WITH WARNINGS"
        pers = f" -> Persisted to '{self.persist_path}'" if self.persist_path else ""
        return (
            f"Repository Indexing [{status}]: Ingested {self.documents_ingested}/{self.documents_scanned} "
            f"documents ({self.documents_skipped} skipped). Generated {self.total_chunks} chunks -> "
            f"{self.total_vectors_stored} vectors indexed in {self.duration_seconds:.2f}s{pers}."
        )


class RepositoryIndexer:
    """
    Controlled indexer for local software repositories.
    
    Safety Rules:
    1. Root Protection: Refuses to index root directories (e.g. 'C:\\', '/') to protect system privacy.
    2. Exclusion Enforcement: Blocks .env, credentials, secrets, .git, node_modules, .venv, and build caches.
    3. File Size Bounds: Refuses files exceeding 10MB to avoid memory exhaustion.
    """

    ROOT_PATHS: Set[str] = {"/", "\\", "c:\\", "c:/", "d:\\", "d:/", "e:\\", "e:/"}

    def __init__(
        self,
        vector_store: Optional[BaseVectorStore] = None,
        embedding_model: Optional[BaseEmbeddingModel] = None,
        chunker: Optional[BaseChunker] = None,
        dimension: Optional[int] = None,
        persist_path: Optional[str] = None,
    ) -> None:
        self.persist_path = persist_path
        if embedding_model is not None:
            self.embedding_model = embedding_model
            self.dimension = embedding_model.dimension
        else:
            self.dimension = dimension or 64
            self.embedding_model = MockEmbeddingModel(dimension=self.dimension)

        self.vector_store = vector_store or InMemoryVectorStore(
            dimension=self.dimension,
            persist_path=self.persist_path,
        )

        if hasattr(self.vector_store, "embedding_model_name"):
            self.vector_store.embedding_model_name = self.embedding_model.model_name
            self.vector_store.is_semantic = self.embedding_model.is_semantic

        self.chunker = chunker or RecursiveCharacterChunker(chunk_size=300, chunk_overlap=40)

        self.indexing_pipeline = RAGIndexingPipeline(
            chunker=self.chunker,
            embedding_model=self.embedding_model,
            vector_store=self.vector_store,
        )

    def index_repository(
        self,
        directory_path: str,
        recursive: bool = True,
        persist_to_disk: bool = True,
    ) -> IndexingSummary:
        """
        Indexes all valid engineering documents in directory_path.
        """
        start_time = time.time()
        norm_dir = os.path.abspath(directory_path)

        # Safety Check 1: Root directory exclusion
        norm_clean = norm_dir.lower().rstrip("\\/")
        if norm_clean in self.ROOT_PATHS or len(norm_clean) <= 3:
            raise SecurityValidationError(
                f"Safety rejection: Indexing root or unrestricted directory '{directory_path}' is prohibited."
            )

        if not os.path.exists(norm_dir):
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        if not os.path.isdir(norm_dir):
            raise NotADirectoryError(f"Target path is not a directory: {directory_path}")

        # Setup ingestion pipeline anchored to target directory
        validator = SecurityValidator(authorized_roots=[norm_dir])
        ingestion_pipeline = KnowledgeIngestionPipeline(security_validator=validator)

        # 1. Ingest files into Document models
        ingest_report = ingestion_pipeline.ingest_directory(
            directory_path=norm_dir,
            recursive=recursive,
        )

        valid_docs = ingest_report.documents
        doc_count = len(valid_docs)

        # 2. Chunk, embed, and store
        idx_report = self.indexing_pipeline.index_documents(valid_docs)

        # 3. Optional persistence
        saved_path = None
        if persist_to_disk and hasattr(self.vector_store, "persist"):
            target_path = self.persist_path or os.path.join(norm_dir, ".autoops", "rag_index.json")
            try:
                self.vector_store.persist(target_path)
                saved_path = target_path
            except Exception as e:
                idx_report.add_error("vector_store", f"Persistence failed: {e}")

        duration = time.time() - start_time

        errors = [f"{e.get('document_id')}: {e.get('error')}" for e in idx_report.errors]

        return IndexingSummary(
            directory_path=norm_dir,
            documents_scanned=ingest_report.total_files_discovered,
            documents_ingested=idx_report.successful_documents,
            documents_skipped=ingest_report.skipped_count + idx_report.skipped_documents,
            total_chunks=idx_report.total_chunks,
            total_vectors_stored=idx_report.total_vectors_stored,
            persist_path=saved_path,
            duration_seconds=duration,
            is_success=idx_report.is_success,
            errors=errors,
        )

    def get_retrieval_service(self) -> RetrievalService:
        """Returns a ready-to-use RetrievalService over the indexed vector store."""
        return RetrievalService(
            vector_store=self.vector_store,
            embedding_model=self.embedding_model,
        )
