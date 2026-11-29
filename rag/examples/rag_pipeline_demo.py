"""rag_pipeline_demo.py - Practical Offline and Online RAG Pipeline Demonstration.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphase 7.4)

Demonstrates three mandatory engineering workflows:
1. Log Investigation Workflow: Diagnosing connection drops and stack traces.
2. Source-Code Understanding Workflow: Explaining token signing and verification logic.
3. Test-Failure Investigation Workflow: Correlating test assertion failures with implementation.

Offline & Online Execution:
- By default, runs completely offline using the deterministic mock LLM provider.
- Clearly flags simulated outputs with `is_simulated = True`.
- Can be switched to a real provider (e.g., Gemini, OpenAI, Ollama) via command line or environment.
"""

import sys
import os
import argparse
from typing import List, Optional, Dict, Any

# Ensure repository root is on sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rag.documents.models import Document
from rag.chunking.recursive_chunker import RecursiveCharacterChunker
from rag.embeddings.mock_embeddings import MockEmbeddingModel
from rag.vector_store.memory_store import InMemoryVectorStore
from rag.indexing.pipeline import RAGIndexingPipeline
from rag.retrieval.service import RetrievalService
from rag.pipeline.pipeline import RAGPipeline
from rag.pipeline.models import RAGResponse
from rag.workflows.log_investigation import LogInvestigationWorkflow
from rag.workflows.code_understanding import CodeUnderstandingWorkflow
from rag.workflows.test_failure import TestFailureInvestigationWorkflow

from llm.providers.manager import create_default_provider_manager


def build_demo_knowledge_base() -> RetrievalService:
    """Ingests representative AutoOps engineering documents into the vector store."""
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

    store = InMemoryVectorStore(dimension=64)
    embed_model = MockEmbeddingModel(dimension=64)
    chunker = RecursiveCharacterChunker(chunk_size=180, chunk_overlap=30)
    pipeline = RAGIndexingPipeline(
        chunker=chunker,
        embedding_model=embed_model,
        vector_store=store,
    )
    report = pipeline.index_documents([log_doc, code_doc, doc_md])
    print(f"[*] Knowledge base ready: {report.summary()}")

    return RetrievalService(
        vector_store=store,
        embedding_model=embed_model,
    )


def display_rag_response(workflow_name: str, response: RAGResponse) -> None:
    """Pretty prints the RAGResponse with clear section distinction."""
    print("\n" + "=" * 80)
    print(f"WORKFLOW: {workflow_name.upper()}")
    print("=" * 80)
    print(f"Query: {response.query}")
    print(f"Provider: {response.provider} | Model: {response.model}")
    print(f"Is Simulated (Mock): {response.is_simulated}")
    print(f"Evidence Sufficiency: {response.evidence_sufficiency.upper()}")
    print(f"Supporting Sources ({len(response.sources)}): {', '.join(response.sources)}")

    print("\n--- FINDINGS & ANSWER ---")
    print(response.answer)

    if response.facts:
        print("\n--- OBSERVED FACTS (Direct Evidence) ---")
        for f in response.facts:
            print(f"  • {f}")

    if response.hypotheses:
        print("\n--- HYPOTHESES (Possible Causes) ---")
        for h in response.hypotheses:
            print(f"  ? {h}")

    if response.recommended_actions:
        print("\n--- RECOMMENDED ACTIONS & VERIFICATION ---")
        for i, a in enumerate(response.recommended_actions, start=1):
            print(f"  {i}. {a}")


def run_all_demonstrations(provider_name: Optional[str] = None) -> None:
    print("=" * 80)
    print("AutoOps AI - Phase 7.4 Demonstration: RAG Pipeline & LLM Integration")
    print("=" * 80)

    # 1. Setup Retrieval Knowledge Base
    retrieval_service = build_demo_knowledge_base()

    # 2. Setup Provider Manager
    pm = None
    if provider_name:
        try:
            pm = create_default_provider_manager()
            print(f"[*] Configured real provider manager with default: {provider_name}")
        except Exception as e:
            print(f"[!] Warning: Could not initialize provider manager ({e}); using offline mock.")
            pm = None
    else:
        print("[*] Running in 100% offline mode with DeterministicMockLLMProvider (is_simulated=True).")

    # 3. Instantiate RAG Pipeline
    pipeline = RAGPipeline(
        retrieval_service=retrieval_service,
        provider_manager=pm,
        default_provider=provider_name,
    )

    # =========================================================================
    # Demonstration 1: Log Investigation Workflow
    # =========================================================================
    log_workflow = LogInvestigationWorkflow(pipeline)
    log_query = "Connection refused to redis://127.0.0.1:6379 in TestSessionRunner"
    log_resp = log_workflow.investigate(log_query, top_k=2)
    display_rag_response("Log Investigation", log_resp)

    # =========================================================================
    # Demonstration 2: Source-Code Understanding Workflow
    # =========================================================================
    code_workflow = CodeUnderstandingWorkflow(pipeline)
    code_query = "How does AuthService generate and verify JWT authentication tokens?"
    code_resp = code_workflow.explain(code_query, top_k=2, file_type="python")
    display_rag_response("Source-Code Understanding", code_resp)

    # =========================================================================
    # Demonstration 3: Test-Failure Investigation Workflow
    # =========================================================================
    test_workflow = TestFailureInvestigationWorkflow(pipeline)
    test_query = "TestSessionRunner failed with unrecoverable dependency failure on connect_backend"
    test_resp = test_workflow.investigate_failure(
        failure_details=test_query,
        test_name="tests.test_runner.connect_backend",
        top_k=2,
    )
    display_rag_response("Test-Failure Investigation", test_resp)

    print("\n" + "=" * 80)
    print("Phase 7.4 All Three Demonstrations Completed Successfully!")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoOps RAG Pipeline & LLM Integration Demo")
    parser.add_argument("--provider", type=str, default=None, help="Optional live provider (openai, anthropic, gemini, ollama)")
    args = parser.parse_args()

    # Allow environment variable override without embedding secrets
    active_provider = args.provider or os.environ.get("AUTOOPS_LLM_PROVIDER")
    run_all_demonstrations(active_provider)
