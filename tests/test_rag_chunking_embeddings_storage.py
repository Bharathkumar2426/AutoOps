"""test_rag_chunking_embeddings_storage.py - Unit & Integration Tests for Phase 7.2.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Verifies:
1. Chunk models, deterministic ID generation, and serialization.
2. FixedSizeChunker (char/word modes, overlap, short/empty document handling).
3. RecursiveCharacterChunker (hierarchical separators, language presets, metadata preservation).
4. Embedding models (dimension validation, NaN/Inf rejection, MockEmbeddingModel determinism & L2 norm).
5. SentenceTransformerEmbeddingModel adapter and OptionalDependencyError handling.
6. InMemoryVectorStore CRUD operations, duplicate policies, document deletion, and persistence.
7. RAGConfig serialization and synchronization.
8. Integrated RAGIndexingPipeline execution, batch processing, telemetry, and error isolation.
"""

import os
import math
import tempfile
from unittest.mock import MagicMock, patch
import pytest

from rag.documents.models import Document, DocumentMetadata
from rag.chunking.models import Chunk, compute_chunk_id
from rag.chunking.base import (
    BaseChunker,
    ChunkingError,
    InvalidChunkingParameterError,
)
from rag.chunking.fixed_chunker import FixedSizeChunker
from rag.chunking.recursive_chunker import (
    RecursiveCharacterChunker,
    LANGUAGE_SEPARATORS,
)
from rag.embeddings.base import (
    BaseEmbeddingModel,
    EmbeddingResult,
    EmbeddingError,
    EmbeddingDimensionMismatchError,
    InvalidEmbeddingVectorError,
)
from rag.embeddings.mock_embeddings import MockEmbeddingModel
from rag.embeddings.local_embeddings import SentenceTransformerEmbeddingModel
from rag.loaders.base import OptionalDependencyError
from rag.vector_store.base import (
    VectorRecord,
    BaseVectorStore,
    VectorStoreError,
    VectorDimensionMismatchError,
    InvalidVectorError,
    DuplicateRecordError,
    RecordNotFoundError,
)
from rag.vector_store.memory_store import InMemoryVectorStore
from rag.config import (
    RAGConfig,
    ChunkingConfig,
    EmbeddingConfig,
    VectorStoreConfig,
    ChunkingStrategy,
)
from rag.indexing.report import IndexingReport
from rag.indexing.pipeline import RAGIndexingPipeline


# ============================================================================
# 1. Chunk Model and Identification Tests
# ============================================================================

def test_chunk_creation_and_deterministic_id():
    """Verify chunk creation computes deterministic ID and correct metadata."""
    doc_id = "doc_test_123"
    text = "AutoOps chunking subsystem test."
    chunk = Chunk.create(
        document_id=doc_id,
        text=text,
        chunk_index=0,
        total_chunks=1,
        start_char=0,
        source_path="src/test.py",
        metadata={"service": "auth"},
    )

    assert chunk.document_id == doc_id
    assert chunk.text == text
    assert chunk.start_char == 0
    assert chunk.end_char == len(text)
    assert chunk.char_count == len(text)
    assert chunk.token_count == len(text.split())
    assert chunk.metadata["service"] == "auth"
    assert chunk.source_path == "src/test.py"
    assert chunk.chunk_id.startswith(f"{doc_id}_chunk_0000_")

    # Verify ID determinism
    id_again = compute_chunk_id(doc_id, 0, text)
    assert chunk.chunk_id == id_again


def test_chunk_serialization_cycle():
    """Verify Chunk to_dict and from_dict roundtrip."""
    chunk = Chunk.create(
        document_id="doc_abc",
        text="Sample text for roundtrip serialization.",
        chunk_index=2,
        total_chunks=5,
        start_char=100,
        metadata={"priority": "high"},
    )
    d = chunk.to_dict()
    reconstructed = Chunk.from_dict(d)

    assert reconstructed.chunk_id == chunk.chunk_id
    assert reconstructed.document_id == chunk.document_id
    assert reconstructed.text == chunk.text
    assert reconstructed.chunk_index == 2
    assert reconstructed.total_chunks == 5
    assert reconstructed.start_char == 100
    assert reconstructed.end_char == chunk.end_char
    assert reconstructed.metadata == {"priority": "high"}


# ============================================================================
# 2. Chunker Parameter Validation Tests
# ============================================================================

@pytest.mark.parametrize("size,overlap", [
    (0, 0),
    (-10, 5),
    (100, -1),
    (100, 100),
    (50, 60),
])
def test_invalid_chunker_parameters(size, overlap):
    """Verify that invalid chunk_size and chunk_overlap raise InvalidChunkingParameterError."""
    with pytest.raises(InvalidChunkingParameterError):
        FixedSizeChunker(chunk_size=size, chunk_overlap=overlap)

    with pytest.raises(InvalidChunkingParameterError):
        RecursiveCharacterChunker(chunk_size=size, chunk_overlap=overlap)


def test_invalid_fixed_chunker_mode():
    """Verify invalid mode in FixedSizeChunker raises error."""
    with pytest.raises(InvalidChunkingParameterError):
        FixedSizeChunker(chunk_size=100, chunk_overlap=10, mode="unsupported_mode")


# ============================================================================
# 3. FixedSizeChunker Tests
# ============================================================================

def test_fixed_chunker_char_mode():
    """Verify character-mode chunking with overlap."""
    text = "0123456789" * 10  # 100 chars
    chunker = FixedSizeChunker(chunk_size=30, chunk_overlap=10, mode="char")
    chunks = chunker.split_text(text, document_id="doc_nums")

    assert len(chunks) > 1
    # Check overlap across adjacent chunks
    for i in range(len(chunks) - 1):
        assert chunks[i].chunk_index == i
        assert chunks[i].total_chunks == len(chunks)
        # Verify overlap slice
        trailing_part = chunks[i].text[-10:]
        leading_part = chunks[i + 1].text[:10]
        assert trailing_part == leading_part


def test_fixed_chunker_word_mode():
    """Verify word-mode chunking with overlap."""
    words = [f"word{i}" for i in range(50)]
    text = " ".join(words)
    chunker = FixedSizeChunker(chunk_size=15, chunk_overlap=5, mode="word")
    chunks = chunker.split_text(text, document_id="doc_words")

    assert len(chunks) > 1
    for ch in chunks:
        assert ch.token_count <= 15
        assert ch.document_id == "doc_words"


def test_fixed_chunker_empty_and_short():
    """Verify empty text returns empty list, and short text returns single chunk."""
    chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
    assert chunker.split_text("") == []
    assert chunker.split_text("   \n\t  ") == []

    short = "Short text."
    chunks = chunker.split_text(short, document_id="doc_short")
    assert len(chunks) == 1
    assert chunks[0].text == short
    assert chunks[0].chunk_index == 0
    assert chunks[0].total_chunks == 1


# ============================================================================
# 4. RecursiveCharacterChunker Tests
# ============================================================================

def test_recursive_chunker_paragraphs_and_sentences():
    """Verify recursive chunking splits across paragraph boundaries first."""
    p1 = "Paragraph 1: AutoOps is an Intelligent Software Engineering Assistant."
    p2 = "Paragraph 2: It integrates test result analysis and automated debugging."
    p3 = "Paragraph 3: RAG components ground LLM responses with source repository context."
    full_text = f"{p1}\n\n{p2}\n\n{p3}"

    chunker = RecursiveCharacterChunker(chunk_size=100, chunk_overlap=15)
    chunks = chunker.split_text(full_text, document_id="doc_rag")

    assert len(chunks) >= 3
    # Check that chunks preserve source information
    for ch in chunks:
        assert ch.document_id == "doc_rag"
        assert len(ch.text) > 0


def test_recursive_chunker_language_presets():
    """Verify language-aware splitting for Python code."""
    python_code = (
        "class TestWorker:\n"
        "    def run(self):\n"
        "        pass\n\n"
        "class MetricsCollector:\n"
        "    def collect(self):\n"
        "        return 42\n"
    )
    chunker = RecursiveCharacterChunker(
        chunk_size=60,
        chunk_overlap=10,
        language="python",
    )
    chunks = chunker.split_text(python_code, document_id="doc_py")
    assert len(chunks) >= 2
    # Verify class definitions start cleanly
    assert any("TestWorker" in ch.text for ch in chunks)
    assert any("MetricsCollector" in ch.text for ch in chunks)


def test_split_document_metadata_preservation():
    """Verify split_document propagates Document metadata correctly."""
    doc = Document.create(
        source_path="d:/projects/AutoOps/test.py",
        extracted_text="def test_example():\n    assert True\n",
        file_type="python",
    )
    chunker = RecursiveCharacterChunker(chunk_size=200, chunk_overlap=20)
    chunks = chunker.split_document(doc)

    assert len(chunks) == 1
    assert chunks[0].document_id == doc.document_id
    assert chunks[0].source_path == doc.source_path
    assert chunks[0].metadata["file_type"] == "python"
    assert chunks[0].metadata["source_name"] == "test.py"


def test_split_empty_document():
    """Verify split_document returns empty list on empty document."""
    doc = Document.create(
        source_path="empty.txt",
        extracted_text="",
        file_type="text",
    )
    chunker = RecursiveCharacterChunker(chunk_size=100, chunk_overlap=10)
    assert chunker.split_document(doc) == []


# ============================================================================
# 5. Embedding Model Interface and MockEmbeddingModel Tests
# ============================================================================

def test_mock_embedding_determinism_and_norm():
    """Verify deterministic vector generation and unit L2 normalization."""
    model = MockEmbeddingModel(dimension=64, normalize=True, seed=42)
    text = "AutoOps deterministic embedding test"

    v1 = model.embed_text(text)
    v2 = model.embed_text(text)

    # Determinism
    assert v1 == v2
    assert len(v1) == 64

    # Unit L2 Norm
    l2_norm = math.sqrt(sum(x * x for x in v1))
    assert pytest.approx(l2_norm, rel=1e-5) == 1.0

    # Non-semantic flag
    assert model.is_semantic is False
    assert model.metadata["is_semantic"] is False


def test_mock_embedding_distinct_vectors():
    """Verify that different texts produce distinct vectors."""
    model = MockEmbeddingModel(dimension=64)
    v_a = model.embed_text("Authentication failed with HTTP 401")
    v_b = model.embed_text("Memory limit exceeded in garbage collector")

    assert v_a != v_b


def test_mock_embedding_batch():
    """Verify embed_batch matches embed_text outputs."""
    model = MockEmbeddingModel(dimension=32)
    texts = ["First line", "Second line", "Third line"]
    batch_vecs = model.embed_batch(texts)

    assert len(batch_vecs) == 3
    for text, vec in zip(texts, batch_vecs):
        single_vec = model.embed_text(text)
        assert vec == single_vec


def test_embedding_dimension_validation():
    """Verify BaseEmbeddingModel validates output dimension."""
    class BadDimensionModel(BaseEmbeddingModel):
        def embed_text(self, text: str):
            return [0.1, 0.2]  # Returns 2 dimensions when expected is 4

    bad_model = BadDimensionModel(model_name="bad-dim", dimension=4)
    with pytest.raises(EmbeddingDimensionMismatchError):
        bad_model.embed_batch(["test text"])


def test_embedding_non_finite_rejection():
    """Verify BaseEmbeddingModel rejects NaN and Inf values."""
    class NanModel(BaseEmbeddingModel):
        def embed_text(self, text: str):
            return [0.1, float("nan"), 0.3, 0.4]

    nan_model = NanModel(model_name="nan-dim", dimension=4)
    with pytest.raises(InvalidEmbeddingVectorError):
        nan_model.embed_batch(["test text"])


def test_sentence_transformer_missing_package():
    """Verify SentenceTransformerEmbeddingModel raises OptionalDependencyError when missing."""
    import sys
    adapter = SentenceTransformerEmbeddingModel(model_name="all-MiniLM-L6-v2", dimension=384)
    assert adapter.is_semantic is True
    # Simulate missing optional dependency deterministically
    with patch.dict(sys.modules, {"sentence_transformers": None}):
        with pytest.raises(OptionalDependencyError):
            adapter.embed_text("Sample input query")


# ============================================================================
# 6. Vector Storage Tests
# ============================================================================

def test_vector_record_serialization():
    """Verify VectorRecord to_dict and from_dict roundtrip."""
    rec = VectorRecord(
        chunk_id="chunk_1",
        document_id="doc_1",
        vector=[0.1, 0.2, 0.3, 0.4],
        text="Sample chunk content",
        metadata={"file": "runner.py"},
    )
    d = rec.to_dict()
    reconstructed = VectorRecord.from_dict(d)

    assert reconstructed.chunk_id == rec.chunk_id
    assert reconstructed.document_id == rec.document_id
    assert reconstructed.vector == rec.vector
    assert reconstructed.text == rec.text
    assert reconstructed.metadata == rec.metadata


def test_in_memory_vector_store_crud():
    """Verify addition, retrieval, update, contains, and deletion in InMemoryVectorStore."""
    store = InMemoryVectorStore(dimension=4)

    r1 = VectorRecord("c1", "docA", [1.0, 0.0, 0.0, 0.0], "text 1")
    r2 = VectorRecord("c2", "docA", [0.0, 1.0, 0.0, 0.0], "text 2")
    r3 = VectorRecord("c3", "docB", [0.0, 0.0, 1.0, 0.0], "text 3")

    # Add batch
    added = store.add_batch([r1, r2, r3])
    assert added == 3
    assert store.count() == 3

    # Retrieval and contains
    assert store.contains("c1")
    assert store.get("c1") == r1
    assert store.get("non_existent") is None

    # Document retrieval
    docA_recs = store.get_by_document("docA")
    assert len(docA_recs) == 2
    assert set(r.chunk_id for r in docA_recs) == {"c1", "c2"}

    # Update
    updated_r1 = VectorRecord("c1", "docA", [0.5, 0.5, 0.0, 0.0], "updated text 1")
    store.update(updated_r1)
    assert store.get("c1").text == "updated text 1"

    # Update non-existent raises error
    with pytest.raises(RecordNotFoundError):
        store.update(VectorRecord("c99", "docX", [0.1, 0.2, 0.3, 0.4], "no exist"))

    # Delete single chunk
    assert store.delete_chunk("c1") is True
    assert store.delete_chunk("c1") is False  # already deleted
    assert store.count() == 2

    # Delete by document
    deleted_count = store.delete_document("docA")
    assert deleted_count == 1  # only c2 remained
    assert store.count() == 1
    assert store.contains("c3")

    # Clear
    store.clear()
    assert store.count() == 0


def test_vector_store_duplicate_policies():
    """Verify overwrite, skip, and error duplicate policies."""
    r = VectorRecord("c_dup", "doc1", [0.1, 0.2, 0.3, 0.4], "original")
    r_dup = VectorRecord("c_dup", "doc1", [0.5, 0.6, 0.7, 0.8], "new version")

    # Policy: error
    store_err = InMemoryVectorStore(dimension=4, on_duplicate="error")
    store_err.add(r)
    with pytest.raises(DuplicateRecordError):
        store_err.add(r_dup)

    # Policy: skip
    store_skip = InMemoryVectorStore(dimension=4, on_duplicate="skip")
    store_skip.add(r)
    store_skip.add(r_dup)
    assert store_skip.get("c_dup").text == "original"

    # Policy: overwrite
    store_ow = InMemoryVectorStore(dimension=4, on_duplicate="overwrite")
    store_ow.add(r)
    store_ow.add(r_dup)
    assert store_ow.get("c_dup").text == "new version"


def test_vector_store_validation_rejections():
    """Verify vector dimension mismatch and non-finite numbers are rejected."""
    store = InMemoryVectorStore(dimension=4)

    # Wrong dimension
    with pytest.raises(VectorDimensionMismatchError):
        store.add(VectorRecord("c_bad", "doc1", [0.1, 0.2], "bad dim"))

    # NaN vector
    with pytest.raises(InvalidVectorError):
        store.add(VectorRecord("c_nan", "doc1", [0.1, float("nan"), 0.3, 0.4], "nan vector"))

    # Inf vector
    with pytest.raises(InvalidVectorError):
        store.add(VectorRecord("c_inf", "doc1", [0.1, float("inf"), 0.3, 0.4], "inf vector"))


def test_vector_store_persistence():
    """Verify saving and loading vector store to/from disk."""
    store = InMemoryVectorStore(dimension=3)
    store.add(VectorRecord("c1", "doc1", [0.1, 0.2, 0.3], "text 1"))
    store.add(VectorRecord("c2", "doc2", [0.4, 0.5, 0.6], "text 2"))

    with tempfile.TemporaryDirectory() as tmpdir:
        fpath = os.path.join(tmpdir, "store.json")
        store.persist(fpath)
        assert os.path.exists(fpath)

        # Load into clean store
        new_store = InMemoryVectorStore(dimension=3)
        loaded_count = new_store.load(fpath)
        assert loaded_count == 2
        assert new_store.count() == 2
        assert new_store.get("c1").text == "text 1"
        assert new_store.get("c2").vector == [0.4, 0.5, 0.6]

        # Dimension mismatch on load raises error
        bad_dim_store = InMemoryVectorStore(dimension=4)
        with pytest.raises(VectorDimensionMismatchError):
            bad_dim_store.load(fpath)


# ============================================================================
# 7. RAGConfig and Indexing Pipeline Tests
# ============================================================================

def test_rag_config_defaults_and_roundtrip():
    """Verify RAGConfig serialization, default values, and dimension sync."""
    cfg = RAGConfig(
        embedding=EmbeddingConfig(dimension=64),
        vector_store=VectorStoreConfig(dimension=128),  # should be synchronized to 64
    )
    assert cfg.vector_store.dimension == 64

    data = cfg.to_dict()
    reconstructed = RAGConfig.from_dict(data)
    assert reconstructed.embedding.dimension == 64
    assert reconstructed.chunking.strategy == ChunkingStrategy.RECURSIVE


def test_rag_indexing_pipeline_end_to_end():
    """Verify end-to-end flow: Document -> Chunking -> Embedding -> Vector Store."""
    pipeline = RAGIndexingPipeline.from_config(
        RAGConfig(
            chunking=ChunkingConfig(chunk_size=120, chunk_overlap=20),
            embedding=EmbeddingConfig(dimension=32),
            vector_store=VectorStoreConfig(dimension=32),
        )
    )

    doc1 = Document.create(
        source_path="src/service.py",
        extracted_text="def process():\n    return 'OK'\n\ndef validate():\n    return True\n",
        file_type="python",
    )
    doc2 = Document.create(
        source_path="docs/guide.md",
        extracted_text="# User Guide\nThis is the complete user manual for AutoOps.",
        file_type="markdown",
    )
    empty_doc = Document.create(
        source_path="empty.log",
        extracted_text="   \n   ",
        file_type="log",
    )

    report = pipeline.index_documents([doc1, doc2, empty_doc])

    assert report.total_documents == 3
    assert report.successful_documents == 2
    assert report.skipped_documents == 1
    assert report.failed_documents == 0
    assert report.total_chunks > 0
    assert report.total_vectors_stored == report.total_chunks
    assert report.is_success is True
    assert pipeline.vector_store.count() == report.total_vectors_stored


def test_rag_indexing_pipeline_error_isolation():
    """Verify error in one document does not stop indexing of subsequent documents."""
    class FailingChunker(BaseChunker):
        def split_text(self, text, document_id=None, source_path="", metadata=None):
            if "fail_trigger" in text:
                raise ChunkingError("Simulated chunking failure on malformed syntax")
            return [Chunk.create(document_id or "d", text, 0, 1)]

    chunker = FailingChunker(chunk_size=100, chunk_overlap=10)
    embed_model = MockEmbeddingModel(dimension=16)
    vector_store = InMemoryVectorStore(dimension=16)

    pipeline = RAGIndexingPipeline(
        chunker=chunker,
        embedding_model=embed_model,
        vector_store=vector_store,
    )

    doc_ok_1 = Document.create("file1.txt", "Normal valid document text", "text")
    doc_bad = Document.create("bad.txt", "This has fail_trigger inside", "text")
    doc_ok_2 = Document.create("file2.txt", "Another normal valid document", "text")

    report = pipeline.index_documents([doc_ok_1, doc_bad, doc_ok_2])

    assert report.total_documents == 3
    assert report.successful_documents == 2
    assert report.failed_documents == 1
    assert report.is_success is False
    assert len(report.errors) == 1
    assert report.errors[0]["document_id"] == doc_bad.document_id
    assert "Simulated chunking failure" in report.errors[0]["error"]
    assert vector_store.count() == 2


# ============================================================================
# 8. Genuine Semantic Embedding Provider & Resolution Tests
# ============================================================================

class _DummySentenceTransformerBackend:
    """Offline deterministic mock for sentence-transformers backend model."""
    def __init__(self, dimension: int = 384):
        self._dim = dimension

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, texts, normalize_embeddings: bool = True, batch_size: int = 32):
        val = 1.0 / (self._dim ** 0.5) if normalize_embeddings else 1.0
        if isinstance(texts, str):
            return [val] * self._dim
        return [[val] * self._dim for _ in texts]


def test_sentence_transformer_mock_model_embedding():
    """Verify SentenceTransformerEmbeddingModel produces valid 384-dim vectors with injected backend."""
    dummy_backend = _DummySentenceTransformerBackend(dimension=384)
    model = SentenceTransformerEmbeddingModel(
        model_name="all-MiniLM-L6-v2",
        dimension=384,
        model=dummy_backend,
    )

    assert model.is_semantic is True
    assert model.dimension == 384

    # Single text embedding
    vec = model.embed_text("Semantic search query")
    assert len(vec) == 384
    assert all(isinstance(x, float) for x in vec)

    # Batch embedding
    batch = model.embed_batch(["First doc", "Second doc"])
    assert len(batch) == 2
    assert len(batch[0]) == 384
    assert len(batch[1]) == 384


def test_sentence_transformer_metadata_and_diagnostics():
    """Verify diagnostics and metadata distinguish genuine semantic embeddings from mock."""
    from rag.reports import get_embedding_diagnostics

    dummy_backend = _DummySentenceTransformerBackend(dimension=384)
    sem_model = SentenceTransformerEmbeddingModel(
        model_name="all-MiniLM-L6-v2",
        dimension=384,
        model=dummy_backend,
    )
    meta = sem_model.metadata
    assert meta["provider"] == "sentence-transformers"
    assert meta["is_semantic"] is True
    assert meta["dimension"] == 384

    diag = get_embedding_diagnostics(sem_model)
    assert diag["provider"] == "sentence-transformers"
    assert diag["is_semantic"] is True
    assert diag["nature"] == "genuine_semantic"

    mock_model = MockEmbeddingModel(dimension=64)
    mock_diag = get_embedding_diagnostics(mock_model)
    assert mock_diag["provider"] == "mock"
    assert mock_diag["is_semantic"] is False
    assert mock_diag["nature"] == "lexical_mock_fallback"


def test_embedding_config_for_semantic_and_create_model():
    """Verify EmbeddingConfig helpers for semantic and mock models."""
    sem_cfg = EmbeddingConfig.for_semantic(model_name="all-MiniLM-L6-v2")
    assert sem_cfg.provider == "sentence-transformers"
    assert sem_cfg.dimension == 384
    assert sem_cfg.model_name == "all-MiniLM-L6-v2"

    mock_cfg = EmbeddingConfig.for_mock(dimension=64)
    assert mock_cfg.provider == "mock"
    assert mock_cfg.dimension == 64
    created_mock = mock_cfg.create_model()
    assert isinstance(created_mock, MockEmbeddingModel)
    assert created_mock.dimension == 64


def test_resolve_embedding_model_priorities():
    """Verify resolution hierarchy: explicit args > env vars > index file > default mock."""
    from rag.embeddings.factory import resolve_embedding_model
    import json

    # 1. Explicit provider
    dummy_backend = _DummySentenceTransformerBackend(dimension=384)
    m_sem = resolve_embedding_model(provider="sentence-transformers", model_instance=dummy_backend)
    assert isinstance(m_sem, SentenceTransformerEmbeddingModel)
    assert m_sem.dimension == 384

    m_mock = resolve_embedding_model(provider="mock", dimension=32)
    assert isinstance(m_mock, MockEmbeddingModel)
    assert m_mock.dimension == 32

    # 2. Environment variable
    with patch.dict(os.environ, {"AUTOOPS_EMBEDDING_PROVIDER": "sentence-transformers"}):
        m_env = resolve_embedding_model(model_instance=dummy_backend)
        assert isinstance(m_env, SentenceTransformerEmbeddingModel)

    # 3. Persisted index file inspection
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({
            "version": "1.0",
            "dimension": 384,
            "embedding_model": "all-MiniLM-L6-v2",
            "is_semantic": True,
            "records": []
        }, f)
        temp_idx = f.name

    try:
        m_idx = resolve_embedding_model(index_path=temp_idx, model_instance=dummy_backend)
        assert isinstance(m_idx, SentenceTransformerEmbeddingModel)
        assert m_idx.dimension == 384
    finally:
        if os.path.exists(temp_idx):
            os.unlink(temp_idx)

    # 4. Default fallback
    m_default = resolve_embedding_model()
    assert isinstance(m_default, MockEmbeddingModel)
    assert m_default.dimension == 64


def test_vector_store_dimension_mismatch_rejection():
    """Verify vector store strictly rejects loading index with incompatible dimension."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "store_64.json")
        store_64 = InMemoryVectorStore(dimension=64)
        store_64.embedding_model_name = "autoops-mock-embedding"
        store_64.is_semantic = False
        store_64.add(VectorRecord("c1", "d1", [0.1] * 64, "text"))
        store_64.persist(path)

        store_384 = InMemoryVectorStore(dimension=384)
        with pytest.raises(VectorDimensionMismatchError) as exc_info:
            store_384.load(path)

        assert "384" in str(exc_info.value)
        assert "64" in str(exc_info.value)


def test_repository_indexer_with_semantic_embedding_model():
    """Verify RepositoryIndexer integrates semantic embedding model metadata."""
    from rag.repository_indexer import RepositoryIndexer

    dummy_backend = _DummySentenceTransformerBackend(dimension=384)
    sem_model = SentenceTransformerEmbeddingModel(
        model_name="all-MiniLM-L6-v2",
        dimension=384,
        model=dummy_backend,
    )

    indexer = RepositoryIndexer(
        embedding_model=sem_model,
    )

    assert indexer.vector_store.dimension == 384
    assert indexer.vector_store.embedding_model_name == "all-MiniLM-L6-v2"
    assert indexer.vector_store.is_semantic is True

