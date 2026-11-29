"""retrieval_demo.py - Practical AutoOps Information Retrieval Demonstration.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.3)

Demonstrates:
1. Ingesting & indexing diverse AutoOps technical assets (Python service, CI failure log, architecture doc).
2. Semantic similarity search for conceptual queries (e.g., "user authentication and token validation").
3. Exact technical keyword retrieval for code identifiers and exceptions (e.g., "ConnectionRefusedError", "AuthService").
4. Hybrid search combining dense vectors and BM25 lexical signals via Reciprocal Rank Fusion (RRF).
5. Metadata filtering restricting search scope by file type or source file.
6. Local candidate reranking improving precision with phrase and header alignment.
"""

import sys
import os
from typing import List

# Ensure repository root is on sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rag.documents.models import Document
from rag.chunking.recursive_chunker import RecursiveCharacterChunker
from rag.embeddings.mock_embeddings import MockEmbeddingModel
from rag.vector_store.memory_store import InMemoryVectorStore
from rag.indexing.pipeline import RAGIndexingPipeline
from rag.config import RAGConfig, ChunkingConfig, EmbeddingConfig, VectorStoreConfig
from rag.retrieval.service import RetrievalService
from rag.retrieval.models import RetrievalStrategy
from rag.retrieval.reranking import LexicalContextReranker


def setup_knowledge_base() -> RetrievalService:
    """Creates realistic AutoOps documents, chunks them, and stores vector records."""
    # 1. CI / Test execution log
    log_doc = Document.create(
        source_path="logs/ci/test_runner_error.log",
        extracted_text=(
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
        ),
        file_type="log",
    )

    # 2. Python auth service
    code_doc = Document.create(
        source_path="services/auth_service.py",
        extracted_text=(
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
        ),
        file_type="python",
    )

    # 3. Architecture runbook markdown
    doc_md = Document.create(
        source_path="docs/troubleshooting_runbook.md",
        extracted_text=(
            "# AutoOps Troubleshooting Runbook\n\n"
            "## CI Pipeline Failures and Connection Issues\n"
            "When encountering connection refused errors in test runs, verify that the local Redis service\n"
            "is running at 127.0.0.1:6379 before launching TestSessionRunner.\n\n"
            "### Authentication Service Guidelines\n"
            "Ensure that SECRET_KEY is set in the environment and token expiration time is configured properly."
        ),
        file_type="markdown",
    )

    # Index into vector store
    store = InMemoryVectorStore(dimension=64)
    embed_model = MockEmbeddingModel(dimension=64)
    chunker = RecursiveCharacterChunker(chunk_size=180, chunk_overlap=30)
    pipeline = RAGIndexingPipeline(
        chunker=chunker,
        embedding_model=embed_model,
        vector_store=store,
    )
    report = pipeline.index_documents([log_doc, code_doc, doc_md])
    print(f"[*] Knowledge base initialized: {report.summary()}")

    # Build retrieval service
    return RetrievalService(
        vector_store=store,
        embedding_model=embed_model,
        reranker=LexicalContextReranker(),
    )


def print_results(title: str, results: list) -> None:
    print(f"\n--- {title} (Found: {len(results)}) ---")
    for r in results:
        preview = r.text.splitlines()[0][:70] if r.text else ""
        scores = []
        if r.semantic_score is not None:
            scores.append(f"sem={r.semantic_score:.4f}")
        if r.keyword_score is not None:
            scores.append(f"kw={r.keyword_score:.4f}")
        if r.fusion_score is not None:
            scores.append(f"rrf={r.fusion_score:.4f}")
        if r.rerank_score is not None:
            scores.append(f"rerank={r.rerank_score:.4f}")
        scores_str = ", ".join(scores) if scores else f"score={r.score:.4f}"

        print(f"  #{r.rank} [{r.source_path}] ({scores_str})\n     Line: \"{preview}\"")


def run_demo() -> None:
    print("=" * 80)
    print("AutoOps AI - Phase 7.3 Demonstration: Information Retrieval & Search Strategies")
    print("=" * 80)

    service = setup_knowledge_base()

    # Scenario 1: Semantic Retrieval (Conceptual question)
    query_sem = "user session expiration and token verification"
    res_sem = service.search_semantic(query_sem, top_k=2)
    print_results(f"1. Semantic Search for '{query_sem}'", res_sem)

    # Scenario 2: Keyword Retrieval (Exact technical identifier)
    query_kw = "ConnectionRefusedError redis://127.0.0.1:6379"
    res_kw = service.search_keyword(query_kw, top_k=2)
    print_results(f"2. Keyword Search for '{query_kw}'", res_kw)

    # Scenario 3: Hybrid Retrieval with Reciprocal Rank Fusion
    query_hyb = "AuthService JWT secret token generation"
    res_hyb = service.search_hybrid(query_hyb, top_k=3, rerank=False)
    print_results(f"3. Hybrid Search (RRF) for '{query_hyb}'", res_hyb)

    # Scenario 4: Metadata Filtering (Restrict search to Python code only)
    query_filt = "connection issues and authentication"
    res_filt = service.search_hybrid(
        query=query_filt,
        top_k=2,
        filters={"file_type": "python"},
    )
    print_results(f"4. Metadata Filtered Search (file_type='python') for '{query_filt}'", res_filt)

    # Scenario 5: Hybrid Retrieval with Local Reranking
    query_rerank = "TestSessionRunner connection refused retry policy"
    res_before_rerank = service.search_hybrid(query_rerank, top_k=3, rerank=False)
    print_results(f"5a. Hybrid Search (Before Reranking) for '{query_rerank}'", res_before_rerank)

    res_after_rerank = service.search_hybrid(query_rerank, top_k=3, rerank=True)
    print_results(f"5b. Hybrid Search (After Reranking) for '{query_rerank}'", res_after_rerank)

    print("\n" + "=" * 80)
    print("Phase 7.3 Retrieval Demonstration Completed Successfully!")
    print("=" * 80)


if __name__ == "__main__":
    run_demo()
