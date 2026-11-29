"""config.py - Central Configuration for AutoOps RAG Architecture.

AutoOps AI - Phase 7: RAG Fundamentals, Knowledge Ingestion & Retrieval (Subphases 7.1 - 7.3)

Provides:
- ChunkingConfig: Parameters governing chunking strategy, window size, and separators.
- EmbeddingConfig: Parameters governing model selection, dimension, and normalization.
- VectorStoreConfig: Parameters governing vector storage backend, dimension, and duplicate handling.
- RetrievalConfig: Parameters governing search strategy, Top-K, thresholds, RRF, and reranking.
- RAGConfig: Unified top-level configuration object.
"""

from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
import enum


class ChunkingStrategy(str, enum.Enum):
    """Supported chunking strategies."""
    RECURSIVE = "recursive"
    FIXED = "fixed"


class RetrievalStrategyConfig(str, enum.Enum):
    """Supported retrieval strategies in configuration."""
    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


@dataclass
class ChunkingConfig:
    """Configuration for text chunkers."""
    strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE
    chunk_size: int = 500
    chunk_overlap: int = 50
    separators: Optional[List[str]] = None
    language: Optional[str] = None
    keep_separators: bool = True
    mode: str = "char"  # for fixed chunker: 'char' or 'word'

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy.value if isinstance(self.strategy, ChunkingStrategy) else self.strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "separators": list(self.separators) if self.separators else None,
            "language": self.language,
            "keep_separators": self.keep_separators,
            "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChunkingConfig":
        strat = data.get("strategy", ChunkingStrategy.RECURSIVE)
        if isinstance(strat, str):
            strat = ChunkingStrategy(strat)
        return cls(
            strategy=strat,
            chunk_size=data.get("chunk_size", 500),
            chunk_overlap=data.get("chunk_overlap", 50),
            separators=data.get("separators"),
            language=data.get("language"),
            keep_separators=data.get("keep_separators", True),
            mode=data.get("mode", "char"),
        )


@dataclass
class EmbeddingConfig:
    """Configuration for embedding models."""
    model_name: str = "autoops-mock-embedding"
    dimension: int = 128
    normalize: bool = True
    seed: int = 42
    provider: str = "mock"  # "mock", "sentence-transformers"
    device: Optional[str] = None

    @classmethod
    def for_semantic(
        cls,
        model_name: str = "all-MiniLM-L6-v2",
        dimension: int = 384,
        device: Optional[str] = None,
        normalize: bool = True,
    ) -> "EmbeddingConfig":
        """Convenience constructor for genuine semantic SentenceTransformers models."""
        return cls(
            model_name=model_name,
            dimension=dimension,
            normalize=normalize,
            provider="sentence-transformers",
            device=device,
        )

    @classmethod
    def for_mock(
        cls,
        dimension: int = 64,
        seed: int = 42,
        normalize: bool = True,
    ) -> "EmbeddingConfig":
        """Convenience constructor for deterministic mock models."""
        return cls(
            model_name="autoops-mock-embedding",
            dimension=dimension,
            normalize=normalize,
            seed=seed,
            provider="mock",
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "normalize": self.normalize,
            "seed": self.seed,
            "provider": self.provider,
            "device": self.device,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmbeddingConfig":
        provider = data.get("provider")
        model_name = data.get("model_name", "autoops-mock-embedding")
        if not provider:
            if "minilm" in model_name.lower() or "sentence" in model_name.lower():
                provider = "sentence-transformers"
            else:
                provider = "mock"

        dim = data.get("dimension")
        if dim is None:
            dim = 384 if provider == "sentence-transformers" else 128

        return cls(
            model_name=model_name,
            dimension=dim,
            normalize=data.get("normalize", True),
            seed=data.get("seed", 42),
            provider=provider,
            device=data.get("device"),
        )

    def create_model(self, model_instance: Optional[Any] = None) -> Any:
        """Instantiates the configured BaseEmbeddingModel."""
        from rag.embeddings.factory import resolve_embedding_model
        return resolve_embedding_model(
            provider=self.provider,
            model_name=self.model_name,
            dimension=self.dimension,
            device=self.device,
            normalize=self.normalize,
            seed=self.seed,
            model_instance=model_instance,
        )


@dataclass
class VectorStoreConfig:
    """Configuration for vector store backends."""
    store_type: str = "memory"
    dimension: int = 128
    on_duplicate: str = "overwrite"
    persist_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "store_type": self.store_type,
            "dimension": self.dimension,
            "on_duplicate": self.on_duplicate,
            "persist_path": self.persist_path,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VectorStoreConfig":
        return cls(
            store_type=data.get("store_type", "memory"),
            dimension=data.get("dimension", 128),
            on_duplicate=data.get("on_duplicate", "overwrite"),
            persist_path=data.get("persist_path"),
        )


@dataclass
class RetrievalConfig:
    """Configuration for retrieval operations."""
    strategy: RetrievalStrategyConfig = RetrievalStrategyConfig.HYBRID
    top_k: int = 5
    min_score: Optional[float] = None
    rrf_k: int = 60
    semantic_weight: float = 1.0
    keyword_weight: float = 1.0
    enable_reranking: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy.value if isinstance(self.strategy, RetrievalStrategyConfig) else self.strategy,
            "top_k": self.top_k,
            "min_score": self.min_score,
            "rrf_k": self.rrf_k,
            "semantic_weight": self.semantic_weight,
            "keyword_weight": self.keyword_weight,
            "enable_reranking": self.enable_reranking,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetrievalConfig":
        strat = data.get("strategy", RetrievalStrategyConfig.HYBRID)
        if isinstance(strat, str):
            strat = RetrievalStrategyConfig(strat)
        return cls(
            strategy=strat,
            top_k=data.get("top_k", 5),
            min_score=data.get("min_score"),
            rrf_k=data.get("rrf_k", 60),
            semantic_weight=data.get("semantic_weight", 1.0),
            keyword_weight=data.get("keyword_weight", 1.0),
            enable_reranking=data.get("enable_reranking", False),
        )


@dataclass
class RAGConfig:
    """
    Unified RAG system configuration.
    """
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)

    def __post_init__(self):
        # Synchronize dimensions across embedding and vector store if not explicitly varied
        if self.vector_store.dimension != self.embedding.dimension:
            self.vector_store.dimension = self.embedding.dimension

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunking": self.chunking.to_dict(),
            "embedding": self.embedding.to_dict(),
            "vector_store": self.vector_store.to_dict(),
            "retrieval": self.retrieval.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RAGConfig":
        chunking_dict = data.get("chunking", {})
        embedding_dict = data.get("embedding", {})
        vector_store_dict = data.get("vector_store", {})
        retrieval_dict = data.get("retrieval", {})
        return cls(
            chunking=ChunkingConfig.from_dict(chunking_dict),
            embedding=EmbeddingConfig.from_dict(embedding_dict),
            vector_store=VectorStoreConfig.from_dict(vector_store_dict),
            retrieval=RetrievalConfig.from_dict(retrieval_dict),
        )
