"""test_rag_retrieval.py - Unit and Integration Tests for Information Retrieval.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.3)

Verifies:
1. RetrievalResult and RetrievalQuery models and dictionary serialization.
2. Cosine similarity calculation, dimension checks, and numerical stability.
3. SemanticRetriever: vector similarity search, Top-K, thresholds, empty store, invalid queries.
4. KeywordRetriever: technical tokenization, code identifiers, exceptions, BM25 scoring.
5. HybridRetriever: Reciprocal Rank Fusion (RRF), deduplication, score attribution.
6. MetadataFilter: single/multiple filters, set membership, nested fields, invalid filters.
7. Reranking: LexicalContextReranker reordering, CrossEncoderReranker dependency fallback.
8. RetrievalService: unified gateway, multi-strategy dispatch, error resilience.
"""

import math
import pytest

from rag.documents.models import Document
from rag.chunking.recursive_chunker import RecursiveCharacterChunker
from rag.embeddings.mock_embeddings import MockEmbeddingModel
from rag.vector_store.base import VectorRecord
from rag.vector_store.memory_store import InMemoryVectorStore
from rag.indexing.pipeline import RAGIndexingPipeline
from rag.retrieval.models import RetrievalResult, RetrievalStrategy, RetrievalQuery
from rag.retrieval.base import InvalidQueryError
from rag.retrieval.filters import MetadataFilter, InvalidFilterError
from rag.retrieval.semantic import SemanticRetriever, compute_cosine_similarity
from rag.retrieval.keyword import KeywordRetriever, tokenize_technical_text
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.reranking import (
    LexicalContextReranker,
    CrossEncoderReranker,
    RerankingError,
)
from rag.retrieval.service import RetrievalService
from rag.loaders.base import OptionalDependencyError
from rag.config import (
    RAGConfig,
    RetrievalConfig,
    RetrievalStrategyConfig,
)


# ============================================================================
# 1. RetrievalResult Model Tests
# ============================================================================

def test_retrieval_result_serialization():
    """Verify RetrievalResult serialization and deserialization roundtrip."""
    result = RetrievalResult(
        chunk_id="chk_001",
        document_id="doc_abc",
        text="def authenticate(user, password): pass",
        source_path="services/auth.py",
        metadata={"file_type": "python", "lines": 12},
        strategy=RetrievalStrategy.HYBRID,
        score=0.875,
        semantic_score=0.75,
        keyword_score=12.4,
        fusion_score=0.875,
        rerank_score=0.92,
        rank=1,
    )
    d = result.to_dict()
    assert d["chunk_id"] == "chk_001"
    assert d["strategy"] == "hybrid"
    assert d["score"] == 0.875

    reconstructed = RetrievalResult.from_dict(d)
    assert reconstructed.chunk_id == result.chunk_id
    assert reconstructed.strategy == RetrievalStrategy.HYBRID
    assert reconstructed.semantic_score == 0.75
    assert reconstructed.keyword_score == 12.4
    assert reconstructed.rank == 1


# ============================================================================
# 2. Cosine Similarity & Semantic Retriever Tests
# ============================================================================

def test_cosine_similarity_computation():
    """Verify cosine similarity calculation properties."""
    # Identical vectors
    v1 = [1.0, 0.0, 0.0]
    assert pytest.approx(compute_cosine_similarity(v1, v1), rel=1e-5) == 1.0

    # Orthogonal vectors
    v2 = [0.0, 1.0, 0.0]
    assert pytest.approx(compute_cosine_similarity(v1, v2), abs=1e-5) == 0.0

    # Opposite vectors
    v3 = [-1.0, 0.0, 0.0]
    assert pytest.approx(compute_cosine_similarity(v1, v3), rel=1e-5) == -1.0

    # Zero norm vector
    v_zero = [0.0, 0.0, 0.0]
    assert compute_cosine_similarity(v1, v_zero) == 0.0

    # Length mismatch raises ValueError
    with pytest.raises(ValueError):
        compute_cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])


def test_semantic_retriever_basic_search():
    """Verify semantic retrieval finds closest vectors with deterministic ordering."""
    store = InMemoryVectorStore(dimension=3)
    embed_model = MockEmbeddingModel(dimension=3, normalize=True)

    # Unit vectors
    store.add(VectorRecord("c_x", "doc1", [1.0, 0.0, 0.0], "x axis content"))
    store.add(VectorRecord("c_y", "doc2", [0.0, 1.0, 0.0], "y axis content"))
    store.add(VectorRecord("c_diag", "doc3", [0.7071, 0.7071, 0.0], "diagonal content"))

    retriever = SemanticRetriever(store, embed_model)

    # Empty query raises InvalidQueryError
    with pytest.raises(InvalidQueryError):
        retriever.retrieve("")

    # Top-K behavior
    results = retriever.retrieve("any query text", top_k=2)
    assert len(results) == 2
    assert results[0].rank == 1
    assert results[1].rank == 2
    assert results[0].score >= results[1].score


def test_semantic_retriever_empty_store_and_threshold():
    """Verify semantic retrieval handles empty stores and similarity thresholds."""
    empty_store = InMemoryVectorStore(dimension=4)
    embed_model = MockEmbeddingModel(dimension=4)
    retriever = SemanticRetriever(empty_store, embed_model)

    assert retriever.retrieve("hello") == []

    # Store with records and threshold
    store = InMemoryVectorStore(dimension=2)
    embed = MockEmbeddingModel(dimension=2)
    store.add(VectorRecord("c1", "d1", [1.0, 0.0], "text 1"))
    store.add(VectorRecord("c2", "d2", [-1.0, 0.0], "text 2"))

    retriever2 = SemanticRetriever(store, embed)
    # High threshold should filter out low or negative similarity
    high_thresh_results = retriever2.retrieve("test", min_score=0.99)
    for r in high_thresh_results:
        assert r.score >= 0.99


# ============================================================================
# 3. Technical Keyword Retriever Tests
# ============================================================================

def test_technical_tokenization():
    """Verify technical tokenizer preserves identifiers, snake_case, and CamelCase."""
    text = "ConnectionRefusedError: redis://127.0.0.1:6379 failed in test_auth_runner.py"
    tokens = tokenize_technical_text(text)

    # Full compound tokens
    assert "connectionrefusederror" in tokens
    assert "test_auth_runner.py" in tokens or "test_auth_runner" in tokens

    # Decomposed parts
    assert "connection" in tokens
    assert "refused" in tokens
    assert "error" in tokens
    assert "auth" in tokens
    assert "runner" in tokens


def test_keyword_retriever_exact_matches():
    """Verify KeywordRetriever scores exact technical matches highest."""
    store = InMemoryVectorStore(dimension=4)
    store.add(VectorRecord(
        "c_conn",
        "doc_log",
        [0.1, 0.2, 0.3, 0.4],
        "ConnectionRefusedError: Failed to connect to redis://127.0.0.1:6379",
        metadata={"file_type": "log"}
    ))
    store.add(VectorRecord(
        "c_auth",
        "doc_code",
        [0.1, 0.2, 0.3, 0.4],
        "class AuthService: def generate_token(self, user_id): return 'token'",
        metadata={"file_type": "python"}
    ))
    store.add(VectorRecord(
        "c_unrelated",
        "doc_doc",
        [0.1, 0.2, 0.3, 0.4],
        "General system architecture overview without errors.",
        metadata={"file_type": "markdown"}
    ))

    retriever = KeywordRetriever(store)

    # Search for exact exception
    results_conn = retriever.retrieve("ConnectionRefusedError redis")
    assert len(results_conn) >= 1
    assert results_conn[0].chunk_id == "c_conn"
    assert results_conn[0].strategy == RetrievalStrategy.KEYWORD
    assert results_conn[0].keyword_score is not None

    # Search for code method
    results_auth = retriever.retrieve("AuthService generate_token")
    assert len(results_auth) >= 1
    assert results_auth[0].chunk_id == "c_auth"

    # Search for completely missing term
    results_none = retriever.retrieve("QuantumComputerNonExistent")
    assert len(results_none) == 0


# ============================================================================
# 4. Metadata Filtering Tests
# ============================================================================

def test_metadata_filter_matching():
    """Verify single, multiple, list inclusion, and nested custom filtering."""
    meta = {
        "file_type": "python",
        "source_name": "auth_service.py",
        "line_count": 45,
        "custom": {
            "tier": "backend",
            "module": "security",
        }
    }

    # Equality
    assert MetadataFilter.matches(meta, {"file_type": "python"}) is True
    assert MetadataFilter.matches(meta, {"file_type": "log"}) is False

    # List membership
    assert MetadataFilter.matches(meta, {"file_type": ["python", "log"]}) is True
    assert MetadataFilter.matches(meta, {"file_type": ["markdown", "json"]}) is False

    # Multiple conditions
    assert MetadataFilter.matches(meta, {"file_type": "python", "source_name": "auth_service.py"}) is True
    assert MetadataFilter.matches(meta, {"file_type": "python", "source_name": "other.py"}) is False

    # Nested custom field
    assert MetadataFilter.matches(meta, {"custom.module": "security"}) is True
    assert MetadataFilter.matches(meta, {"custom.module": "billing"}) is False

    # Missing field evaluates safely to False
    assert MetadataFilter.matches(meta, {"non_existent_field": "val"}) is False


def test_metadata_filter_validation_errors():
    """Verify invalid filter formats raise InvalidFilterError."""
    with pytest.raises(InvalidFilterError):
        MetadataFilter.validate_filters("not_a_dict")

    with pytest.raises(InvalidFilterError):
        MetadataFilter.validate_filters({"": "val"})

    with pytest.raises(InvalidFilterError):
        MetadataFilter.validate_filters({"key": None})


# ============================================================================
# 5. Hybrid Retrieval and RRF Tests
# ============================================================================

def test_hybrid_retriever_rrf_and_deduplication():
    """Verify Reciprocal Rank Fusion combines results and eliminates duplicate chunks."""
    store = InMemoryVectorStore(dimension=32)
    embed_model = MockEmbeddingModel(dimension=32)

    store.add(VectorRecord("c1", "d1", embed_model.embed_text("AuthService token"), "AuthService token verification"))
    store.add(VectorRecord("c2", "d2", embed_model.embed_text("Database pool"), "Database connection pool timeout"))
    store.add(VectorRecord("c3", "d3", embed_model.embed_text("General guide"), "General architecture and overview"))

    sem_retriever = SemanticRetriever(store, embed_model)
    kw_retriever = KeywordRetriever(store)
    hybrid = HybridRetriever(sem_retriever, kw_retriever, rrf_k=60)

    results = hybrid.retrieve("AuthService token", top_k=2)

    assert len(results) <= 2
    # Chunk IDs in results must be unique
    chunk_ids = [r.chunk_id for r in results]
    assert len(chunk_ids) == len(set(chunk_ids))

    top_res = results[0]
    assert top_res.strategy == RetrievalStrategy.HYBRID
    assert top_res.fusion_score is not None
    assert top_res.score == top_res.fusion_score
    assert top_res.rank == 1


# ============================================================================
# 6. Reranking Tests
# ============================================================================

def test_lexical_context_reranker():
    """Verify local reranker elevates exact phrase and header matches."""
    reranker = LexicalContextReranker()

    c1 = RetrievalResult(
        chunk_id="c1",
        document_id="d1",
        text="A brief comment about something else entirely.",
        source_path="file1.txt",
        score=0.9,
    )
    c2 = RetrievalResult(
        chunk_id="c2",
        document_id="d2",
        text="class ConnectionRefusedHandler:\n    Handles redis://127.0.0.1 connection drops",
        source_path="file2.txt",
        score=0.7,
    )

    query = "ConnectionRefusedHandler redis"
    reranked = reranker.rerank(query, [c1, c2], top_k=2)

    assert len(reranked) == 2
    # c2 should now be ranked #1 due to exact header and term coverage
    assert reranked[0].chunk_id == "c2"
    assert reranked[0].rank == 1
    assert reranked[0].rerank_score is not None
    assert reranked[1].rank == 2


def test_cross_encoder_missing_package():
    """Verify CrossEncoderReranker raises OptionalDependencyError when missing."""
    import sys
    from unittest.mock import patch

    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    sample_candidate = RetrievalResult("c1", "d1", "Candidate text", "source.py")
    # Simulate missing optional dependency deterministically
    with patch.dict(sys.modules, {"sentence_transformers": None}):
        with pytest.raises(OptionalDependencyError):
            reranker.rerank("query", [sample_candidate])


# ============================================================================
# 7. Unified Retrieval Service & Integration Tests
# ============================================================================

def test_retrieval_service_multi_strategy_search():
    """Verify RetrievalService supports semantic, keyword, and hybrid search methods."""
    store = InMemoryVectorStore(dimension=16)
    embed_model = MockEmbeddingModel(dimension=16)

    # Ingest test documents via RAGIndexingPipeline
    chunker = RecursiveCharacterChunker(chunk_size=100, chunk_overlap=10)
    pipeline = RAGIndexingPipeline(chunker, embed_model, store)

    d1 = Document.create("src/auth.py", "class AuthService:\n    def verify(self): pass", "python")
    d2 = Document.create("logs/err.log", "ERROR: Connection refused to redis://localhost", "log")
    pipeline.index_documents([d1, d2])

    service = RetrievalService(store, embed_model)

    # 1. Semantic search
    sem_res = service.search_semantic("authentication service", top_k=1)
    assert len(sem_res) == 1
    assert sem_res[0].strategy == RetrievalStrategy.SEMANTIC

    # 2. Keyword search
    kw_res = service.search_keyword("Connection refused", top_k=1)
    assert len(kw_res) == 1
    assert kw_res[0].strategy == RetrievalStrategy.KEYWORD
    assert "err.log" in kw_res[0].source_path

    # 3. Hybrid search with filtering
    hyb_res = service.search_hybrid(
        query="service",
        top_k=2,
        filters={"file_type": "python"},
    )
    assert len(hyb_res) >= 1
    for r in hyb_res:
        assert r.metadata["file_type"] == "python"

    # 4. Hybrid search with reranking
    hyb_rerank_res = service.search_hybrid("AuthService verify", top_k=1, rerank=True)
    assert len(hyb_rerank_res) == 1
    assert hyb_rerank_res[0].rerank_score is not None


def test_rag_config_with_retrieval():
    """Verify RetrievalConfig integration into RAGConfig serialization."""
    cfg = RAGConfig(
        retrieval=RetrievalConfig(
            strategy=RetrievalStrategyConfig.KEYWORD,
            top_k=10,
            rrf_k=30,
            enable_reranking=True,
        )
    )
    d = cfg.to_dict()
    assert d["retrieval"]["strategy"] == "keyword"
    assert d["retrieval"]["top_k"] == 10
    assert d["retrieval"]["enable_reranking"] is True

    reconstructed = RAGConfig.from_dict(d)
    assert reconstructed.retrieval.strategy == RetrievalStrategyConfig.KEYWORD
    assert reconstructed.retrieval.top_k == 10
    assert reconstructed.retrieval.rrf_k == 30
