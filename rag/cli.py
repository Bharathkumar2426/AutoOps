"""cli.py - Command-Line Interface for AutoOps RAG Investigation Layer.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphase 7.5)

Provides unified CLI commands:
- index: Index a local software repository into vector storage.
- ask: Ask an engineering question over an indexed project.
- log: Investigate a log file or error trace.
- test-failure: Investigate a pytest failure or test report.
- code: Inquire about codebase architecture, classes, and methods.
- debug: Run knowledge-grounded debugging assistant.
- diagnostics: Inspect vector store and embedding diagnostics.

Usage:
    python -m rag.cli --help
    python -m rag.cli index --path ./my_project
    python -m rag.cli ask --query "How does authentication work?"
    python -m rag.cli log --file logs/app.log
    python -m rag.cli test-failure --error "AssertionError: expected 200, got 500" --test-name test_login
"""

import sys
import os
import argparse
import json
from typing import Optional, List, Dict, Any

from rag.repository_indexer import RepositoryIndexer
from rag.vector_store.memory_store import InMemoryVectorStore
from rag.vector_store.base import VectorDimensionMismatchError
from rag.loaders.base import OptionalDependencyError
from rag.embeddings.mock_embeddings import MockEmbeddingModel
from rag.embeddings.factory import resolve_embedding_model
from rag.retrieval.service import RetrievalService
from rag.retrieval.models import RetrievalStrategy
from rag.pipeline.pipeline import RAGPipeline
from rag.workflows.log_investigation import LogInvestigationWorkflow
from rag.workflows.code_understanding import CodeUnderstandingWorkflow
from rag.workflows.test_failure import TestFailureInvestigationWorkflow
from rag.workflows.debugging_assistant import DebuggingAssistantWorkflow
from rag.reports import EngineeringInvestigationReport, get_embedding_diagnostics

from llm.providers.manager import ProviderManager, create_default_provider_manager


DEFAULT_INDEX_PATH = os.path.join(".", ".autoops", "rag_index.json")


def load_retrieval_service(
    db_path: Optional[str] = None,
    dimension: Optional[int] = None,
    embedding_provider: Optional[str] = None,
    embedding_model: Optional[str] = None,
    embedding_device: Optional[str] = None,
) -> RetrievalService:
    """
    Loads a RetrievalService from an existing persisted index or creates an empty store.
    Ensures vector store dimension aligns strictly with the active embedding model.
    """
    target_path = db_path or DEFAULT_INDEX_PATH

    embed_model = resolve_embedding_model(
        provider=embedding_provider,
        model_name=embedding_model,
        dimension=dimension,
        device=embedding_device,
        index_path=target_path,
    )

    store = InMemoryVectorStore(dimension=embed_model.dimension)

    if os.path.exists(target_path):
        try:
            store.load(target_path)
        except VectorDimensionMismatchError as vde:
            sys.stderr.write(
                f"\n[!] Vector Dimension Mismatch on '{target_path}':\n"
                f"    {vde}\n"
                f"    Active embedding model: '{embed_model.model_name}' (dimension={embed_model.dimension}).\n"
                f"    The index was generated with a different dimension and cannot be reused.\n"
                f"    Rebuild the index using:\n"
                f"      python -m rag.cli index --path <repo_path> --db-path {target_path} --embedding-provider {getattr(embed_model, 'metadata', {}).get('provider', 'mock')}\n\n"
            )
            raise
        except Exception as e:
            sys.stderr.write(f"Warning: Failed to load index from '{target_path}' ({e}); proceeding with empty store.\n")

    return RetrievalService(vector_store=store, embedding_model=embed_model)


def build_pipeline(
    retrieval_service: RetrievalService,
    provider_name: Optional[str] = None,
) -> RAGPipeline:
    """Builds a RAGPipeline using either a requested real provider or deterministic mock."""
    pm = None
    target_prov = provider_name or os.environ.get("AUTOOPS_LLM_PROVIDER")

    if target_prov:
        try:
            pm = create_default_provider_manager()
        except Exception as e:
            sys.stderr.write(f"Warning: Could not initialize ProviderManager ({e}); using offline mock.\n")

    return RAGPipeline(
        retrieval_service=retrieval_service,
        provider_manager=pm,
        default_provider=target_prov,
    )


def output_report(report: EngineeringInvestigationReport, as_json: bool = False) -> None:
    """Prints investigation report to stdout either as JSON or formatted Markdown."""
    if as_json:
        print(report.to_json(indent=2))
    else:
        print(report.format_markdown())


# ============================================================================
# Command Handlers
# ============================================================================

def handle_index(args: argparse.Namespace) -> int:
    """Handler for 'index' command."""
    target_dir = os.path.abspath(args.path)
    if not os.path.exists(target_dir):
        sys.stderr.write(f"Error: Target directory does not exist: {target_dir}\n")
        return 1

    db_path = args.db_path or os.path.join(target_dir, ".autoops", "rag_index.json")

    # Resolve embedding model for indexing
    embed_prov = getattr(args, "embedding_provider", None)
    embed_model_name = getattr(args, "embedding_model", None)
    embed_device = getattr(args, "embedding_device", None)
    explicit_dim = args.dimension if (args.dimension != 64 or embed_prov == "mock") else None

    try:
        embed_model = resolve_embedding_model(
            provider=embed_prov,
            model_name=embed_model_name,
            dimension=explicit_dim,
            device=embed_device,
        )
    except OptionalDependencyError as ode:
        sys.stderr.write(f"Error: {ode}\n")
        return 1
    except Exception as e:
        sys.stderr.write(f"Error initializing embedding model: {e}\n")
        return 1

    indexer = RepositoryIndexer(
        embedding_model=embed_model,
        dimension=embed_model.dimension,
        persist_path=db_path,
    )

    try:
        summary = indexer.index_repository(
            directory_path=target_dir,
            recursive=not args.non_recursive,
            persist_to_disk=True,
        )
        if args.json:
            print(json.dumps({
                "directory_path": summary.directory_path,
                "documents_scanned": summary.documents_scanned,
                "documents_ingested": summary.documents_ingested,
                "documents_skipped": summary.documents_skipped,
                "total_chunks": summary.total_chunks,
                "total_vectors_stored": summary.total_vectors_stored,
                "persist_path": summary.persist_path,
                "embedding_model": embed_model.model_name,
                "embedding_dimension": embed_model.dimension,
                "is_semantic": embed_model.is_semantic,
                "duration_seconds": round(summary.duration_seconds, 3),
                "is_success": summary.is_success,
                "errors": summary.errors,
            }, indent=2))
        else:
            print(summary.summary())
        return 0 if summary.is_success else 1
    except Exception as e:
        sys.stderr.write(f"Error during repository indexing: {e}\n")
        return 2


def handle_ask(args: argparse.Namespace) -> int:
    """Handler for 'ask' command."""
    if not args.query or not args.query.strip():
        sys.stderr.write("Error: --query must be provided.\n")
        return 1

    try:
        retrieval_service = load_retrieval_service(
            db_path=args.db_path,
            embedding_provider=getattr(args, "embedding_provider", None),
            embedding_model=getattr(args, "embedding_model", None),
            embedding_device=getattr(args, "embedding_device", None),
        )
    except OptionalDependencyError as ode:
        sys.stderr.write(f"Error: {ode}\n")
        return 1
    except VectorDimensionMismatchError as vde:
        sys.stderr.write(f"Error: Vector dimension mismatch - {vde}\n")
        return 1
    except Exception as e:
        sys.stderr.write(f"Error loading retrieval service: {e}\n")
        return 1

    pipeline = build_pipeline(retrieval_service, args.provider)

    try:
        strat = RetrievalStrategy(args.strategy.lower())
    except ValueError:
        sys.stderr.write(f"Error: Invalid strategy '{args.strategy}'. Choose semantic, keyword, or hybrid.\n")
        return 1

    resp = pipeline.query(
        query=args.query,
        task_type="general",
        strategy=strat,
        top_k=args.top_k,
    )

    # Convert to report
    workflow = DebuggingAssistantWorkflow(pipeline)
    report = workflow._build_investigation_report(
        title=f"Engineering Inquiry: {args.query[:50]}",
        question=args.query,
        rag_response=resp,
    )
    output_report(report, args.json)
    return 0


def handle_log(args: argparse.Namespace) -> int:
    """Handler for 'log' command."""
    log_content = None
    if args.file:
        if not os.path.exists(args.file):
            sys.stderr.write(f"Error: Log file not found: {args.file}\n")
            return 1
        with open(args.file, "r", encoding="utf-8", errors="replace") as f:
            log_content = f.read()
    elif args.error:
        log_content = args.error
    else:
        sys.stderr.write("Error: Either --file or --error must be supplied for log investigation.\n")
        return 1

    try:
        retrieval_service = load_retrieval_service(
            db_path=args.db_path,
            embedding_provider=getattr(args, "embedding_provider", None),
            embedding_model=getattr(args, "embedding_model", None),
            embedding_device=getattr(args, "embedding_device", None),
        )
    except OptionalDependencyError as ode:
        sys.stderr.write(f"Error: {ode}\n")
        return 1
    except VectorDimensionMismatchError as vde:
        sys.stderr.write(f"Error: Vector dimension mismatch - {vde}\n")
        return 1

    pipeline = build_pipeline(retrieval_service, args.provider)
    workflow = LogInvestigationWorkflow(pipeline)

    report = workflow.run_investigation(
        log_input=log_content,
        question=args.question,
        top_k=args.top_k,
    )
    output_report(report, args.json)
    return 0


def handle_test_failure(args: argparse.Namespace) -> int:
    """Handler for 'test-failure' command."""
    failure_content = None
    if args.file:
        if not os.path.exists(args.file):
            sys.stderr.write(f"Error: Test report file not found: {args.file}\n")
            return 1
        with open(args.file, "r", encoding="utf-8", errors="replace") as f:
            failure_content = f.read()
    elif args.error:
        failure_content = args.error
    else:
        sys.stderr.write("Error: Either --file or --error must be provided for test failure investigation.\n")
        return 1

    try:
        retrieval_service = load_retrieval_service(
            db_path=args.db_path,
            embedding_provider=getattr(args, "embedding_provider", None),
            embedding_model=getattr(args, "embedding_model", None),
            embedding_device=getattr(args, "embedding_device", None),
        )
    except OptionalDependencyError as ode:
        sys.stderr.write(f"Error: {ode}\n")
        return 1
    except VectorDimensionMismatchError as vde:
        sys.stderr.write(f"Error: Vector dimension mismatch - {vde}\n")
        return 1

    pipeline = build_pipeline(retrieval_service, args.provider)
    workflow = TestFailureInvestigationWorkflow(pipeline)

    report = workflow.run_investigation(
        failure_input=failure_content,
        test_name=args.test_name,
        top_k=args.top_k,
    )
    output_report(report, args.json)
    return 0


def handle_code(args: argparse.Namespace) -> int:
    """Handler for 'code' command."""
    if not args.query or not args.query.strip():
        sys.stderr.write("Error: --query must be provided.\n")
        return 1

    try:
        retrieval_service = load_retrieval_service(
            db_path=args.db_path,
            embedding_provider=getattr(args, "embedding_provider", None),
            embedding_model=getattr(args, "embedding_model", None),
            embedding_device=getattr(args, "embedding_device", None),
        )
    except OptionalDependencyError as ode:
        sys.stderr.write(f"Error: {ode}\n")
        return 1
    except VectorDimensionMismatchError as vde:
        sys.stderr.write(f"Error: Vector dimension mismatch - {vde}\n")
        return 1

    pipeline = build_pipeline(retrieval_service, args.provider)
    workflow = CodeUnderstandingWorkflow(pipeline)

    report = workflow.run_investigation(
        question=args.query,
        file_type=args.file_type,
        top_k=args.top_k,
    )
    output_report(report, args.json)
    return 0


def handle_debug(args: argparse.Namespace) -> int:
    """Handler for 'debug' command."""
    if not args.problem or not args.problem.strip():
        sys.stderr.write("Error: --problem description must be provided.\n")
        return 1

    try:
        retrieval_service = load_retrieval_service(
            db_path=args.db_path,
            embedding_provider=getattr(args, "embedding_provider", None),
            embedding_model=getattr(args, "embedding_model", None),
            embedding_device=getattr(args, "embedding_device", None),
        )
    except OptionalDependencyError as ode:
        sys.stderr.write(f"Error: {ode}\n")
        return 1
    except VectorDimensionMismatchError as vde:
        sys.stderr.write(f"Error: Vector dimension mismatch - {vde}\n")
        return 1

    pipeline = build_pipeline(retrieval_service, args.provider)
    workflow = DebuggingAssistantWorkflow(pipeline)

    report = workflow.run_investigation(
        problem_description=args.problem,
        relevant_context=args.context,
        top_k=args.top_k,
    )
    output_report(report, args.json)
    return 0


def handle_diagnostics(args: argparse.Namespace) -> int:
    """Handler for 'diagnostics' command."""
    target_path = args.db_path or DEFAULT_INDEX_PATH
    try:
        retrieval_service = load_retrieval_service(
            db_path=target_path,
            embedding_provider=getattr(args, "embedding_provider", None),
            embedding_model=getattr(args, "embedding_model", None),
            embedding_device=getattr(args, "embedding_device", None),
        )
    except OptionalDependencyError as ode:
        sys.stderr.write(f"Error: {ode}\n")
        return 1
    except VectorDimensionMismatchError as vde:
        sys.stderr.write(f"Error: Vector dimension mismatch - {vde}\n")
        return 1

    diag = get_embedding_diagnostics(retrieval_service.embedding_model)

    info = {
        "index_file": target_path,
        "index_exists": os.path.exists(target_path),
        "total_records_indexed": retrieval_service.vector_store.count(),
        "vector_dimension": retrieval_service.vector_store.dimension,
        "embedding_diagnostics": diag,
        "active_env_provider": os.environ.get("AUTOOPS_LLM_PROVIDER", "none"),
        "active_env_embedding": os.environ.get("AUTOOPS_EMBEDDING_PROVIDER", "none"),
    }

    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print("=== AutoOps RAG System Diagnostics ===")
        print(f"Index File: {info['index_file']} (Exists: {info['index_exists']})")
        print(f"Total Stored Vectors: {info['total_records_indexed']}")
        print(f"Vector Dimension: {info['vector_dimension']}")
        print(f"Embedding Provider: {diag.get('provider', 'unknown')}")
        print(f"Embedding Model: {diag['model_name']} ({diag['nature']})")
        print(f"Is Genuine Semantic: {diag['is_semantic']}")
        print(f"Limitation / Mode: {diag['limitation']}")
        print(f"Environment LLM Provider: {info['active_env_provider']}")
        print(f"Environment Embedding Provider: {info['active_env_embedding']}")

    return 0


# ============================================================================
# CLI Parser Definition
# ============================================================================

def _add_embedding_args(parser: argparse.ArgumentParser) -> None:
    """Adds common embedding model and provider flags to a subparser."""
    parser.add_argument(
        "--embedding-provider",
        default=None,
        choices=["sentence-transformers", "mock", "auto"],
        help="Embedding provider ('sentence-transformers' for genuine semantic, 'mock' for offline lexical).",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Embedding model identifier (e.g. all-MiniLM-L6-v2 or autoops-mock-embedding).",
    )
    parser.add_argument(
        "--embedding-device",
        default=None,
        help="Device for neural embeddings (cpu, cuda, or None for auto).",
    )


def create_parser() -> argparse.ArgumentParser:
    """Constructs the argument parser for rag.cli."""
    parser = argparse.ArgumentParser(
        prog="python -m rag.cli",
        description="AutoOps AI - Practical RAG Engineering Investigation CLI",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Available subcommands")

    # 1. index
    p_index = subparsers.add_parser("index", help="Index a local software repository into vector storage.")
    p_index.add_argument("--path", "-p", required=True, help="Path to local repository directory.")
    p_index.add_argument("--db-path", default=None, help="Target vector index JSON path (default: ./.autoops/rag_index.json).")
    p_index.add_argument("--dimension", type=int, default=64, help="Embedding dimension (default: 64 for mock, 384 for sentence-transformers).")
    p_index.add_argument("--non-recursive", action="store_true", help="Do not index subdirectories recursively.")
    p_index.add_argument("--json", action="store_true", help="Output summary as JSON.")
    _add_embedding_args(p_index)

    # 2. ask
    p_ask = subparsers.add_parser("ask", help="Ask an engineering question across indexed project files.")
    p_ask.add_argument("--query", "-q", required=True, help="The engineering question.")
    p_ask.add_argument("--strategy", default="hybrid", choices=["semantic", "keyword", "hybrid"], help="Retrieval strategy (default: hybrid).")
    p_ask.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve (default: 5).")
    p_ask.add_argument("--db-path", default=None, help="Path to persisted vector index.")
    p_ask.add_argument("--provider", default=None, help="Optional LLM provider (openai, anthropic, gemini, ollama).")
    p_ask.add_argument("--json", action="store_true", help="Output report as JSON.")
    _add_embedding_args(p_ask)

    # 3. log
    p_log = subparsers.add_parser("log", help="Investigate a log file or error trace.")
    p_log.add_argument("--file", "-f", default=None, help="Path to log file.")
    p_log.add_argument("--error", "-e", default=None, help="Raw error log text.")
    p_log.add_argument("--question", default=None, help="Optional specific question regarding the log.")
    p_log.add_argument("--top-k", type=int, default=5, help="Number of evidence chunks (default: 5).")
    p_log.add_argument("--db-path", default=None, help="Path to persisted vector index.")
    p_log.add_argument("--provider", default=None, help="Optional LLM provider.")
    p_log.add_argument("--json", action="store_true", help="Output report as JSON.")
    _add_embedding_args(p_log)

    # 4. test-failure
    p_tf = subparsers.add_parser("test-failure", help="Investigate a test failure or pytest report.")
    p_tf.add_argument("--file", "-f", default=None, help="Path to pytest or test log file.")
    p_tf.add_argument("--error", "-e", default=None, help="Raw test failure output.")
    p_tf.add_argument("--test-name", default=None, help="Name of failing test function or class.")
    p_tf.add_argument("--top-k", type=int, default=5, help="Number of evidence chunks (default: 5).")
    p_tf.add_argument("--db-path", default=None, help="Path to persisted vector index.")
    p_tf.add_argument("--provider", default=None, help="Optional LLM provider.")
    p_tf.add_argument("--json", action="store_true", help="Output report as JSON.")
    _add_embedding_args(p_tf)

    # 5. code
    p_code = subparsers.add_parser("code", help="Understand a codebase component or architectural flow.")
    p_code.add_argument("--query", "-q", required=True, help="Question about code or architecture.")
    p_code.add_argument("--file-type", default=None, help="Filter by file type (e.g. python, markdown, yaml).")
    p_code.add_argument("--top-k", type=int, default=5, help="Number of evidence chunks (default: 5).")
    p_code.add_argument("--db-path", default=None, help="Path to persisted vector index.")
    p_code.add_argument("--provider", default=None, help="Optional LLM provider.")
    p_code.add_argument("--json", action="store_true", help="Output report as JSON.")
    _add_embedding_args(p_code)

    # 6. debug
    p_debug = subparsers.add_parser("debug", help="Run knowledge-grounded debugging assistant.")
    p_debug.add_argument("--problem", "-p", required=True, help="Developer's problem description.")
    p_debug.add_argument("--context", default=None, help="Optional code or log context snippet.")
    p_debug.add_argument("--top-k", type=int, default=5, help="Number of evidence chunks (default: 5).")
    p_debug.add_argument("--db-path", default=None, help="Path to persisted vector index.")
    p_debug.add_argument("--provider", default=None, help="Optional LLM provider.")
    p_debug.add_argument("--json", action="store_true", help="Output report as JSON.")
    _add_embedding_args(p_debug)

    # 7. diagnostics
    p_diag = subparsers.add_parser("diagnostics", help="Display vector store and embedding diagnostics.")
    p_diag.add_argument("--db-path", default=None, help="Path to persisted vector index.")
    p_diag.add_argument("--json", action="store_true", help="Output diagnostics as JSON.")
    _add_embedding_args(p_diag)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for CLI execution."""
    parser = create_parser()
    args = parser.parse_args(argv)

    if not args.subcommand:
        parser.print_help()
        return 0

    if args.subcommand == "index":
        return handle_index(args)
    elif args.subcommand == "ask":
        return handle_ask(args)
    elif args.subcommand == "log":
        return handle_log(args)
    elif args.subcommand == "test-failure":
        return handle_test_failure(args)
    elif args.subcommand == "code":
        return handle_code(args)
    elif args.subcommand == "debug":
        return handle_debug(args)
    elif args.subcommand == "diagnostics":
        return handle_diagnostics(args)

    return 0


if __name__ == "__main__":
    sys.exit(main())
