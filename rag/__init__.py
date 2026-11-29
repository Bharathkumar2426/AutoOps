"""rag - Retrieval-Augmented Generation Architecture for AutoOps.

AutoOps AI - Phase 7: RAG Fundamentals, Knowledge Ingestion, Chunking, Embeddings,
Vector Storage, Retrieval Strategies, RAG Pipeline, and Practical Investigation Workflows
(Subphases 7.1, 7.2, 7.3, 7.4, and 7.5)

Provides:
- documents: Standardized Document, DocumentMetadata, IngestionStatus, and TextPreprocessor.
- loaders: Format loaders (TextLoader, MarkdownLoader, CodeLoader, PDFLoader) and LoaderFactory.
- ingestion: KnowledgeIngestionPipeline, SecurityValidator, and IngestionReport.
- chunking: Chunk, BaseChunker, FixedSizeChunker, RecursiveCharacterChunker.
- embeddings: BaseEmbeddingModel, MockEmbeddingModel, SentenceTransformerEmbeddingModel.
- vector_store: BaseVectorStore, VectorRecord, InMemoryVectorStore.
- indexing: RAGIndexingPipeline, IndexingReport, RepositoryIndexer, IndexingSummary.
- retrieval: RetrievalService, SemanticRetriever, KeywordRetriever, HybridRetriever,
  MetadataFilter, LexicalContextReranker, CrossEncoderReranker, RetrievalResult.
- pipeline: RAGPipeline, RAGResponse, ContextBuilder, RAGPromptBuilder, DeterministicMockLLMProvider.
- workflows: LogInvestigationWorkflow, CodeUnderstandingWorkflow, TestFailureInvestigationWorkflow,
  DebuggingAssistantWorkflow.
- reports: EngineeringInvestigationReport, get_embedding_diagnostics.
- config: RAGConfig, ChunkingConfig, EmbeddingConfig, VectorStoreConfig, RetrievalConfig.
"""

from .documents import (
    Document,
    DocumentMetadata,
    IngestionStatus,
    compute_deterministic_id,
    TextPreprocessor,
)

from .loaders import (
    BaseDocumentLoader,
    LoaderError,
    UnsupportedFormatError,
    OptionalDependencyError,
    TextLoader,
    MarkdownLoader,
    CodeLoader,
    PDFLoader,
    LoaderFactory,
    get_default_loader_factory,
    LANGUAGE_MAP,
)

from .ingestion import (
    SecurityValidator,
    SecurityValidationError,
    IngestionReport,
    KnowledgeIngestionPipeline,
    DEFAULT_IGNORED_DIRECTORIES,
    DEFAULT_SECRET_PATTERNS,
)

from .chunking import (
    Chunk,
    compute_chunk_id,
    BaseChunker,
    FixedSizeChunker,
    RecursiveCharacterChunker,
    ChunkingError,
    InvalidChunkingParameterError,
    LANGUAGE_SEPARATORS,
)

from .embeddings import (
    BaseEmbeddingModel,
    EmbeddingResult,
    EmbeddingError,
    EmbeddingDimensionMismatchError,
    InvalidEmbeddingVectorError,
    MockEmbeddingModel,
    SentenceTransformerEmbeddingModel,
)

from .vector_store import (
    VectorRecord,
    BaseVectorStore,
    VectorStoreError,
    VectorDimensionMismatchError,
    InvalidVectorError,
    DuplicateRecordError,
    RecordNotFoundError,
    InMemoryVectorStore,
)

from .indexing import (
    RAGIndexingPipeline,
    IndexingReport as RAGIndexingReport,
)

from .repository_indexer import (
    RepositoryIndexer,
    IndexingSummary,
)

from .retrieval import (
    RetrievalResult,
    RetrievalStrategy,
    RetrievalQuery,
    BaseRetriever,
    RetrievalError,
    InvalidQueryError,
    InvalidFilterError,
    RerankingError,
    MetadataFilter,
    SemanticRetriever,
    compute_cosine_similarity,
    KeywordRetriever,
    tokenize_technical_text,
    HybridRetriever,
    BaseReranker,
    LexicalContextReranker,
    CrossEncoderReranker,
    RetrievalService,
)

from .pipeline import (
    RAGResponse,
    ContextBuilder,
    RAGPromptBuilder,
    RAGPipeline,
    DeterministicMockLLMProvider,
)

from .workflows import (
    BaseRAGWorkflow,
    LogInvestigationWorkflow,
    CodeUnderstandingWorkflow,
    TestFailureInvestigationWorkflow,
    DebuggingAssistantWorkflow,
)

from .reports import (
    EngineeringInvestigationReport,
    get_embedding_diagnostics,
)

from .config import (
    RAGConfig,
    ChunkingConfig,
    EmbeddingConfig,
    VectorStoreConfig,
    RetrievalConfig,
    ChunkingStrategy,
    RetrievalStrategyConfig,
)

__all__ = [
    # Documents
    "Document",
    "DocumentMetadata",
    "IngestionStatus",
    "compute_deterministic_id",
    "TextPreprocessor",
    # Loaders
    "BaseDocumentLoader",
    "LoaderError",
    "UnsupportedFormatError",
    "OptionalDependencyError",
    "TextLoader",
    "MarkdownLoader",
    "CodeLoader",
    "PDFLoader",
    "LoaderFactory",
    "get_default_loader_factory",
    "LANGUAGE_MAP",
    # Ingestion
    "SecurityValidator",
    "SecurityValidationError",
    "IngestionReport",
    "KnowledgeIngestionPipeline",
    "DEFAULT_IGNORED_DIRECTORIES",
    "DEFAULT_SECRET_PATTERNS",
    # Chunking
    "Chunk",
    "compute_chunk_id",
    "BaseChunker",
    "FixedSizeChunker",
    "RecursiveCharacterChunker",
    "ChunkingError",
    "InvalidChunkingParameterError",
    "LANGUAGE_SEPARATORS",
    # Embeddings
    "BaseEmbeddingModel",
    "EmbeddingResult",
    "EmbeddingError",
    "EmbeddingDimensionMismatchError",
    "InvalidEmbeddingVectorError",
    "MockEmbeddingModel",
    "SentenceTransformerEmbeddingModel",
    # Vector Store
    "VectorRecord",
    "BaseVectorStore",
    "VectorStoreError",
    "VectorDimensionMismatchError",
    "InvalidVectorError",
    "DuplicateRecordError",
    "RecordNotFoundError",
    "InMemoryVectorStore",
    # Indexing
    "RAGIndexingPipeline",
    "RAGIndexingReport",
    "RepositoryIndexer",
    "IndexingSummary",
    # Retrieval
    "RetrievalResult",
    "RetrievalStrategy",
    "RetrievalQuery",
    "BaseRetriever",
    "RetrievalError",
    "InvalidQueryError",
    "InvalidFilterError",
    "RerankingError",
    "MetadataFilter",
    "SemanticRetriever",
    "compute_cosine_similarity",
    "KeywordRetriever",
    "tokenize_technical_text",
    "HybridRetriever",
    "BaseReranker",
    "LexicalContextReranker",
    "CrossEncoderReranker",
    "RetrievalService",
    # Pipeline & LLM Integration
    "RAGResponse",
    "ContextBuilder",
    "RAGPromptBuilder",
    "RAGPipeline",
    "DeterministicMockLLMProvider",
    # Workflows
    "BaseRAGWorkflow",
    "LogInvestigationWorkflow",
    "CodeUnderstandingWorkflow",
    "TestFailureInvestigationWorkflow",
    "DebuggingAssistantWorkflow",
    # Reports & Diagnostics
    "EngineeringInvestigationReport",
    "get_embedding_diagnostics",
    # Configuration
    "RAGConfig",
    "ChunkingConfig",
    "EmbeddingConfig",
    "VectorStoreConfig",
    "RetrievalConfig",
    "ChunkingStrategy",
    "RetrievalStrategyConfig",
]
