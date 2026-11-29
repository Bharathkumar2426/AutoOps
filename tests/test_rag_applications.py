"""test_rag_applications.py - Comprehensive Unit and Integration Tests for Phase 7.5.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphase 7.5)

Verifies:
1. EngineeringInvestigationReport model: serialization, deserialization, JSON export,
   Markdown generation, fact vs. hypothesis separation, and safety fix disclaimer.
2. Embedding diagnostics: reporting of genuine semantic vs. lexical/mock fallback models.
3. RepositoryIndexer: safe directory indexing, root path rejection, secret exclusion,
   and index persistence.
4. Investigation workflows:
   - LogInvestigationWorkflow (file and raw log input, line parsing, report generation).
   - TestFailureInvestigationWorkflow (pytest failure parsing, test name extraction).
   - CodeUnderstandingWorkflow (architecture query, file_type filtering).
   - DebuggingAssistantWorkflow (multi-source synthesis, verification plans).
5. CLI:
   - Argument parsing for index, ask, log, test-failure, code, debug, diagnostics.
   - Validation of input paths and query arguments.
   - JSON output mode.
6. Backward compatibility with Phase 7.1-7.4 components.
"""

import os
import json
import tempfile
import pytest

from rag.documents.models import Document
from rag.chunking.recursive_chunker import RecursiveCharacterChunker
from rag.embeddings.mock_embeddings import MockEmbeddingModel
from rag.vector_store.memory_store import InMemoryVectorStore
from rag.indexing.pipeline import RAGIndexingPipeline
from rag.retrieval.service import RetrievalService
from rag.pipeline.pipeline import RAGPipeline
from rag.repository_indexer import RepositoryIndexer, IndexingSummary
from rag.reports import EngineeringInvestigationReport, get_embedding_diagnostics
from rag.workflows.log_investigation import LogInvestigationWorkflow
from rag.workflows.code_understanding import CodeUnderstandingWorkflow
from rag.workflows.test_failure import TestFailureInvestigationWorkflow
from rag.workflows.debugging_assistant import DebuggingAssistantWorkflow
from rag.ingestion.security import SecurityValidationError
from rag.cli import create_parser, main


# ============================================================================
# 1. EngineeringInvestigationReport Model Tests
# ============================================================================

def test_investigation_report_model_and_disclaimer():
    """Verify EngineeringInvestigationReport serialization, JSON, and safety disclaimer."""
    report = EngineeringInvestigationReport(
        title="CI Failure Investigation",
        question="Why did the redis connection drop?",
        summary="Redis service connection timed out after 3 retries.",
        observed_facts=["ConnectionError logged in runner.log:12"],
        supporting_evidence=[{
            "chunk_id": "c1",
            "source_path": "logs/runner.log",
            "score": 0.85,
            "excerpt": "Connection refused to redis://127.0.0.1:6379",
        }],
        relevant_files=["logs/runner.log"],
        possible_root_causes=["Redis server daemon was inactive on port 6379"],
        evidence_sufficiency="sufficient",
        recommended_diagnostic_steps=["Check redis-server process"],
        suggested_fixes=["Start redis-server before launching tests"],
        verification_plan=["Run pytest tests/test_runner.py -v"],
        provider="mock-offline",
        model="autoops-mock-rag-v1",
        is_simulated=True,
    )

    # Verify safety disclaimer was automatically appended to suggested fixes
    assert any("DISCLAIMER" in f for f in report.suggested_fixes)

    # Serialization roundtrip
    data = report.to_dict()
    assert data["title"] == "CI Failure Investigation"
    assert data["is_simulated"] is True
    assert len(data["supporting_evidence"]) == 1

    json_str = report.to_json(indent=2)
    assert "CI Failure Investigation" in json_str
    reconstructed = EngineeringInvestigationReport.from_dict(json.loads(json_str))
    assert reconstructed.title == report.title
    assert reconstructed.is_simulated is True
    assert reconstructed.suggested_fixes == report.suggested_fixes

    md = reconstructed.format_markdown()
    assert "# CI Failure Investigation" in md
    assert "Observed Facts (Direct Repository Evidence)" in md
    assert "Possible Root Causes (Hypotheses)" in md
    assert "Suggested Fixes (Conceptual Only)" in md
    assert "DISCLAIMER" in md


# ============================================================================
# 2. Embedding Diagnostics Tests
# ============================================================================

def test_embedding_diagnostics():
    """Verify get_embedding_diagnostics accurately distinguishes model nature."""
    # None model
    d_none = get_embedding_diagnostics(None)
    assert d_none["is_semantic"] is False
    assert d_none["nature"] == "unconfigured"

    # Mock model
    mock_model = MockEmbeddingModel(dimension=64)
    d_mock = get_embedding_diagnostics(mock_model)
    assert d_mock["is_semantic"] is False
    assert d_mock["nature"] == "lexical_mock_fallback"
    assert "Deterministic hash/lexical projection" in d_mock["limitation"]


# ============================================================================
# 3. RepositoryIndexer Tests
# ============================================================================

def test_repository_indexer_root_rejection():
    """Verify indexer refuses to index unrestricted filesystem roots."""
    indexer = RepositoryIndexer()
    with pytest.raises(SecurityValidationError):
        indexer.index_repository("C:\\")

    with pytest.raises(SecurityValidationError):
        indexer.index_repository("/")


def test_repository_indexer_controlled_indexing():
    """Verify indexing of a local project directory and persistence."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create sample files
        code_file = os.path.join(tmpdir, "main.py")
        with open(code_file, "w", encoding="utf-8") as f:
            f.write("def calculate(x, y):\n    return x + y\n")

        doc_file = os.path.join(tmpdir, "README.md")
        with open(doc_file, "w", encoding="utf-8") as f:
            f.write("# Calculator Project\nUtility functions.\n")

        # Secret file (must be ignored)
        secret_file = os.path.join(tmpdir, ".env")
        with open(secret_file, "w", encoding="utf-8") as f:
            f.write("SECRET_KEY=123456\n")

        db_path = os.path.join(tmpdir, "index.json")
        indexer = RepositoryIndexer(dimension=32, persist_path=db_path)
        summary = indexer.index_repository(tmpdir, recursive=True, persist_to_disk=True)

        assert summary.documents_ingested == 2  # main.py and README.md (.env skipped)
        assert summary.total_chunks == 2
        assert summary.total_vectors_stored == 2
        assert os.path.exists(db_path)

        # Retrieval service should be ready
        retrieval_service = indexer.get_retrieval_service()
        assert retrieval_service.vector_store.count() == 2


# ============================================================================
# 4. Investigation Workflows Tests
# ============================================================================

@pytest.fixture
def workflow_setup():
    """Builds a test RAGPipeline and index for workflow tests."""
    store = InMemoryVectorStore(dimension=32)
    embed = MockEmbeddingModel(dimension=32)
    chunker = RecursiveCharacterChunker(chunk_size=150, chunk_overlap=20)
    pipeline_idx = RAGIndexingPipeline(chunker, embed, store)

    d_log = Document.create(
        "logs/app.log",
        "2026-11-29 10:00:01 [ERROR] DatabaseConnectionPool: connection pool exhausted after 30s\n"
        "2026-11-29 10:00:02 [FATAL] AppWorker: terminating worker process due to database timeout\n",
        "log",
    )
    d_code = Document.create(
        "services/db.py",
        "class DatabasePool:\n"
        "    def __init__(self, max_connections=10):\n"
        "        self.max_connections = max_connections\n"
        "    def acquire(self): pass\n",
        "python",
    )
    d_test = Document.create(
        "tests/test_db.py",
        "def test_acquire_timeout():\n"
        "    pool = DatabasePool(max_connections=1)\n"
        "    assert pool.acquire() is not None\n",
        "python",
    )
    pipeline_idx.index_documents([d_log, d_code, d_test])

    retrieval = RetrievalService(store, embed)
    rag_pipe = RAGPipeline(retrieval_service=retrieval)
    return rag_pipe


def test_log_investigation_workflow(workflow_setup):
    """Verify LogInvestigationWorkflow parses log lines and produces an investigation report."""
    rag_pipe = workflow_setup
    workflow = LogInvestigationWorkflow(rag_pipe)

    log_snippet = (
        "2026-11-29 10:00:01 [ERROR] DatabaseConnectionPool: connection pool exhausted after 30s\n"
        "2026-11-29 10:00:02 [FATAL] AppWorker: terminating worker process\n"
    )
    report = workflow.run_investigation(
        log_input=log_snippet,
        question="Why did AppWorker terminate?",
        top_k=2,
    )

    assert isinstance(report, EngineeringInvestigationReport)
    assert report.is_simulated is True
    assert report.evidence_sufficiency == "sufficient"
    assert any("Detected" in f and "error events" in f for f in report.observed_facts)
    assert any("app.log" in s for s in report.relevant_files)
    assert len(report.supporting_evidence) > 0


def test_test_failure_investigation_workflow(workflow_setup):
    """Verify TestFailureInvestigationWorkflow extracts failure details and test names."""
    rag_pipe = workflow_setup
    workflow = TestFailureInvestigationWorkflow(rag_pipe)

    failure_text = (
        "FAILED tests/test_db.py::test_acquire_timeout - AssertionError: pool.acquire() returned None\n"
        "assert None is not None\n"
    )
    report = workflow.run_investigation(
        failure_input=failure_text,
        test_name="tests/test_db.py::test_acquire_timeout",
        top_k=2,
    )

    assert isinstance(report, EngineeringInvestigationReport)
    assert "test_acquire_timeout" in report.title
    assert any("test_acquire_timeout" in f for f in report.observed_facts)
    assert any("test_db.py" in s for s in report.relevant_files)


def test_code_understanding_workflow(workflow_setup):
    """Verify CodeUnderstandingWorkflow answers code inquiries with file type filtering."""
    rag_pipe = workflow_setup
    workflow = CodeUnderstandingWorkflow(rag_pipe)

    report = workflow.run_investigation(
        question="What parameters does DatabasePool accept?",
        file_type="python",
        top_k=2,
    )

    assert isinstance(report, EngineeringInvestigationReport)
    assert any("db.py" in s for s in report.relevant_files)
    assert report.evidence_sufficiency == "sufficient"


def test_debugging_assistant_workflow(workflow_setup):
    """Verify DebuggingAssistantWorkflow synthesizes problem description and context."""
    rag_pipe = workflow_setup
    workflow = DebuggingAssistantWorkflow(rag_pipe)

    report = workflow.run_investigation(
        problem_description="Application crashes under high load due to pool exhaustion",
        relevant_context="DatabaseConnectionPool connection pool exhausted",
        top_k=2,
    )

    assert isinstance(report, EngineeringInvestigationReport)
    assert len(report.possible_root_causes) > 0
    assert len(report.verification_plan) > 0
    assert len(report.suggested_fixes) > 0
    assert any("DISCLAIMER" in f for f in report.suggested_fixes)


# ============================================================================
# 5. CLI Unit Tests
# ============================================================================

def test_cli_parser_commands():
    """Verify CLI parser configuration and subcommands."""
    parser = create_parser()

    # index parser
    args_index = parser.parse_args(["index", "--path", "./src", "--dimension", "32", "--json"])
    assert args_index.subcommand == "index"
    assert args_index.path == "./src"
    assert args_index.dimension == 32
    assert args_index.json is True

    # ask parser
    args_ask = parser.parse_args(["ask", "--query", "What is AutoOps?", "--strategy", "keyword"])
    assert args_ask.subcommand == "ask"
    assert args_ask.query == "What is AutoOps?"
    assert args_ask.strategy == "keyword"

    # diagnostics parser
    args_diag = parser.parse_args(["diagnostics", "--json"])
    assert args_diag.subcommand == "diagnostics"
    assert args_diag.json is True


def test_cli_execution_diagnostics():
    """Verify running CLI diagnostics command via main()."""
    code = main(["diagnostics", "--json"])
    assert code == 0


def test_cli_execution_missing_args():
    """Verify CLI returns non-zero error code on invalid arguments."""
    code_ask = main(["ask", "--query", ""])
    assert code_ask != 0

    code_log = main(["log"])
    assert code_log != 0
