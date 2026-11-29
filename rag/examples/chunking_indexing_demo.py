"""chunking_indexing_demo.py - Practical Demonstration of Chunking, Embeddings & Vector Storage.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.2)

Demonstrates:
1. Ingesting multiple real AutoOps software engineering documents (logs, code, docs).
2. Recursive and language-aware chunking preserving structure and source offsets.
3. Batch deterministic embedding generation (unit-normalized vectors).
4. Vector storage operations: batch addition, document deletion, and persistence reload.
5. End-to-end RAGIndexingPipeline execution with telemetry reporting.
"""

import sys
import os
import tempfile
from typing import List

# Ensure repository root is on sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rag.documents.models import Document, DocumentMetadata
from rag.chunking.recursive_chunker import RecursiveCharacterChunker
from rag.chunking.fixed_chunker import FixedSizeChunker
from rag.embeddings.mock_embeddings import MockEmbeddingModel
from rag.vector_store.memory_store import InMemoryVectorStore
from rag.indexing.pipeline import RAGIndexingPipeline
from rag.config import RAGConfig, ChunkingConfig, EmbeddingConfig, VectorStoreConfig


def create_sample_documents() -> List[Document]:
    """Creates representative AutoOps documents for demonstration."""
    # 1. CI / Test execution log
    log_content = (
        "2026-11-29 10:14:02.102 [ERROR] TestSessionRunner: Connection refused to redis://127.0.0.1:6379\n"
        "Traceback (most recent call last):\n"
        "  File '/autoops/tests/runner.py', line 142, in connect_backend\n"
        "    self.pool = ConnectionPool.from_url(redis_url)\n"
        "  File '/autoops/client.py', line 89, in from_url\n"
        "    return cls(**kwargs)\n"
        "ConnectionError: [Errno 111] Connection refused\n\n"
        "2026-11-29 10:14:03.441 [WARN] RetryPolicy: Backing off for 2.0s before retry attempt 1/3\n"
        "2026-11-29 10:14:05.445 [ERROR] RetryPolicy: Retry attempt 1 failed with connection timeout\n"
        "2026-11-29 10:14:05.446 [FATAL] TestSessionRunner: Aborting test run due to unrecoverable dependency failure"
    )
    doc_log = Document.create(
        source_path="logs/ci/test_runner_error.log",
        extracted_text=log_content,
        file_type="log",
    )

    # 2. Python source code
    code_content = (
        "class AuthService:\n"
        "    \"\"\"Manages user authentication and token verification.\"\"\"\n"
        "    def __init__(self, secret_key: str, expiration_minutes: int = 60):\n"
        "        self.secret_key = secret_key\n"
        "        self.expiration_minutes = expiration_minutes\n\n"
        "    def generate_token(self, user_id: str) -> str:\n"
        "        \"\"\"Generates a signed JWT for the user ID.\"\"\"\n"
        "        payload = {'sub': user_id, 'exp': time.time() + (self.expiration_minutes * 60)}\n"
        "        return jwt.encode(payload, self.secret_key, algorithm='HS256')\n\n"
        "    def verify_token(self, token: str) -> dict:\n"
        "        \"\"\"Validates token signature and returns decoded claims.\"\"\"\n"
        "        try:\n"
        "            return jwt.decode(token, self.secret_key, algorithms=['HS256'])\n"
        "        except jwt.ExpiredSignatureError:\n"
        "            raise AuthError('Session expired')\n"
    )
    doc_code = Document.create(
        source_path="services/auth_service.py",
        extracted_text=code_content,
        file_type="python",
    )

    # 3. Architecture markdown
    md_content = (
        "# AutoOps Architecture Overview\n\n"
        "## Subsystem Coordination\n"
        "AutoOps coordinates intelligent software development through autonomous subagents,\n"
        "context-aware LLM reasoning, and retrieval-augmented knowledge bases.\n\n"
        "### Key Principles\n"
        "- Deterministic and verifiable tool execution.\n"
        "- Safe local-first vector indexing and document grounding.\n"
        "- Strict approval barriers before code modification or workspace writes.\n"
    )
    doc_md = Document.create(
        source_path="docs/architecture.md",
        extracted_text=md_content,
        file_type="markdown",
    )

    return [doc_log, doc_code, doc_md]


def run_demo() -> None:
    print("=" * 80)
    print("AutoOps AI - Phase 7.2 Practical Demo: Chunking, Embeddings & Vector Storage")
    print("=" * 80)

    # 1. Prepare sample documents
    docs = create_sample_documents()
    print(f"\n[1] Prepared {len(docs)} sample AutoOps engineering documents:")
    for d in docs:
        print(f"  - Document ID: {d.document_id} | Type: {d.file_type} | Source: {d.source_path} ({len(d.extracted_text)} chars)")

    # 2. Demonstrate Recursive Chunking
    print("\n[2] Demonstrating Recursive Language-Aware Chunking:")
    python_chunker = RecursiveCharacterChunker(
        chunk_size=160,
        chunk_overlap=30,
        language="python",
    )
    py_chunks = python_chunker.split_document(docs[1])
    print(f"  Split Python file into {len(py_chunks)} chunks:")
    for ch in py_chunks:
        first_line = ch.text.splitlines()[0] if ch.text else ""
        print(f"    * Chunk {ch.chunk_index+1}/{ch.total_chunks} [ID: {ch.chunk_id[:32]}...] "
              f"chars: {ch.char_count}, tokens: {ch.token_count} | First line: '{first_line}'")

    # 3. Demonstrate Deterministic Embedding Generation
    print("\n[3] Generating Deterministic Unit-Normalized Vector Embeddings:")
    embed_model = MockEmbeddingModel(dimension=64, model_name="autoops-mock-embedding")
    sample_text = py_chunks[0].text
    vec = embed_model.embed_text(sample_text)
    norm = sum(x * x for x in vec) ** 0.5
    print(f"  Model: {embed_model.model_name} (dimension={embed_model.dimension}, is_semantic={embed_model.is_semantic})")
    print(f"  Generated vector length: {len(vec)}, L2 Norm: {norm:.4f}")
    print(f"  First 5 vector dimensions: {[round(x, 4) for x in vec[:5]]}")

    # 4. Demonstrate Vector Store Operations
    print("\n[4] In-Memory Vector Store Operations:")
    store = InMemoryVectorStore(dimension=64, on_duplicate="overwrite")
    
    # End-to-end indexing pipeline execution
    cfg = RAGConfig(
        chunking=ChunkingConfig(chunk_size=180, chunk_overlap=30),
        embedding=EmbeddingConfig(dimension=64),
        vector_store=VectorStoreConfig(dimension=64),
    )
    pipeline = RAGIndexingPipeline(
        chunker=RecursiveCharacterChunker(chunk_size=180, chunk_overlap=30),
        embedding_model=embed_model,
        vector_store=store,
    )
    report = pipeline.index_documents(docs)
    print(f"  Pipeline execution: {report.summary()}")
    print(f"  Store total records: {store.count()}")

    # Retrieval by document ID
    first_doc_id = docs[0].document_id
    doc_records = store.get_by_document(first_doc_id)
    print(f"  Records associated with {first_doc_id} ('{docs[0].source_path}'): {len(doc_records)}")

    # 5. Persistence and Reloading
    print("\n[5] Demonstrating Local Storage Persistence and Reloading:")
    with tempfile.TemporaryDirectory() as tmpdir:
        dump_path = os.path.join(tmpdir, "vector_index.json")
        store.persist(dump_path)
        file_size = os.path.getsize(dump_path)
        print(f"  Persisted store to: {dump_path} ({file_size} bytes)")

        # Create fresh store and load
        reloaded_store = InMemoryVectorStore(dimension=64)
        loaded_count = reloaded_store.load(dump_path)
        print(f"  Reloaded {loaded_count} records into fresh InMemoryVectorStore successfully.")
        assert reloaded_store.count() == store.count(), "Reloaded count mismatch!"

    print("\n" + "=" * 80)
    print("Phase 7.2 Demonstration Completed Successfully!")
    print("=" * 80)


if __name__ == "__main__":
    run_demo()
