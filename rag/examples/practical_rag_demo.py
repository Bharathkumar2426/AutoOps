"""practical_rag_demo.py - Comprehensive AutoOps Practical RAG Engineering Demonstrations.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphase 7.5)

Executes all 4 practical engineering workflows against real local sample files:
1. Intelligent Log Investigation: Diagnosing Redis connection failures and log events.
2. Intelligent Test-Failure Investigation: Pytest assertion breakdown and dependency triage.
3. Source-Code Understanding: Class and method architecture inquiry for AuthService.
4. Knowledge-Grounded Debugging Assistant: Cross-correlating logs, code, and runbooks.

Offline & Online Support:
- By default, executes 100% offline using DeterministicMockLLMProvider with clear simulation tags.
- Supports genuine live providers (OpenAI, Anthropic, Gemini, Ollama) via --provider flag.
"""

import sys
import os
import argparse
import tempfile
import shutil
from typing import Optional, List, Dict, Any

# Ensure repository root is on sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rag.repository_indexer import RepositoryIndexer
from rag.pipeline.pipeline import RAGPipeline
from rag.workflows.log_investigation import LogInvestigationWorkflow
from rag.workflows.code_understanding import CodeUnderstandingWorkflow
from rag.workflows.test_failure import TestFailureInvestigationWorkflow
from rag.workflows.debugging_assistant import DebuggingAssistantWorkflow
from rag.reports import EngineeringInvestigationReport

from llm.providers.manager import create_default_provider_manager


def create_demo_repository(target_dir: str) -> None:
    """Creates realistic AutoOps project files in target_dir."""
    os.makedirs(os.path.join(target_dir, "services"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "tests"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "docs"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "logs"), exist_ok=True)

    # 1. Source code: services/auth_service.py
    with open(os.path.join(target_dir, "services", "auth_service.py"), "w", encoding="utf-8") as f:
        f.write(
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

    # 2. Test file: tests/test_runner.py
    with open(os.path.join(target_dir, "tests", "test_runner.py"), "w", encoding="utf-8") as f:
        f.write(
            "def test_connect_backend():\n"
            "    \"\"\"Tests backend connection establishment to cache pool.\"\"\"\n"
            "    redis_url = 'redis://127.0.0.1:6379'\n"
            "    client = Client.from_url(redis_url)\n"
            "    assert client.ping() is True, 'Connection failed'\n"
        )

    # 3. Documentation: docs/troubleshooting_runbook.md
    with open(os.path.join(target_dir, "docs", "troubleshooting_runbook.md"), "w", encoding="utf-8") as f:
        f.write(
            "# AutoOps Troubleshooting Runbook\n\n"
            "## CI Pipeline Failures and Connection Issues\n"
            "When encountering connection refused errors in test runs, verify that the local Redis service\n"
            "is running at 127.0.0.1:6379 before launching TestSessionRunner.\n\n"
            "### Authentication Service Guidelines\n"
            "Ensure that SECRET_KEY is set in the environment and token expiration time is configured properly."
        )

    # 4. Runtime log: logs/ci_error.log
    with open(os.path.join(target_dir, "logs", "ci_error.log"), "w", encoding="utf-8") as f:
        f.write(
            "2026-11-29 10:14:02 [ERROR] TestSessionRunner: Connection refused to redis://127.0.0.1:6379\n"
            "Traceback (most recent call last):\n"
            "  File '/autoops/tests/runner.py', line 142, in connect_backend\n"
            "    self.pool = ConnectionPool.from_url(redis_url)\n"
            "ConnectionError: [Errno 111] Connection refused\n"
            "2026-11-29 10:14:05 [FATAL] TestSessionRunner: Aborting test run due to unrecoverable dependency failure\n"
        )


def print_banner(workflow_title: str) -> None:
    print("\n" + "=" * 80)
    print(f"PRACTICAL DEMONSTRATION: {workflow_title.upper()}")
    print("=" * 80)


def display_report(report: EngineeringInvestigationReport) -> None:
    print(report.format_markdown())


def run_demonstrations(provider_name: Optional[str] = None) -> None:
    print("=" * 80)
    print("AutoOps AI - Phase 7.5 Practical RAG Engineering Demonstrations")
    print("=" * 80)

    # Temporary directory for clean demo repository
    with tempfile.TemporaryDirectory() as demo_dir:
        print(f"\n[1] Creating clean demo repository in temporary workspace: {demo_dir}")
        create_demo_repository(demo_dir)

        # 1. Controlled Repository Indexing
        db_path = os.path.join(demo_dir, ".autoops", "rag_index.json")
        indexer = RepositoryIndexer(dimension=64, persist_path=db_path)
        summary = indexer.index_repository(demo_dir, recursive=True, persist_to_disk=True)
        print(f"[*] {summary.summary()}")

        retrieval_service = indexer.get_retrieval_service()

        # 2. Setup LLM Provider (Real vs Offline Mock)
        pm = None
        target_provider = provider_name or os.environ.get("AUTOOPS_LLM_PROVIDER")
        if target_provider:
            try:
                pm = create_default_provider_manager()
                print(f"[*] Configured real provider manager with default: {target_provider}")
            except Exception as e:
                print(f"[!] Warning: Could not initialize ProviderManager ({e}); using offline mock.")
                pm = None
        else:
            print("[*] Running in 100% offline mode with DeterministicMockLLMProvider (is_simulated=True).")

        pipeline = RAGPipeline(
            retrieval_service=retrieval_service,
            provider_manager=pm,
            default_provider=target_provider,
        )

        # =====================================================================
        # Demonstration 1: Intelligent Log Investigation
        # =====================================================================
        print_banner("1. Intelligent Log Investigation")
        log_workflow = LogInvestigationWorkflow(pipeline)
        log_file_path = os.path.join(demo_dir, "logs", "ci_error.log")
        report_log = log_workflow.run_investigation(
            log_input=log_file_path,
            question="Why did TestSessionRunner abort with connection refused?",
            top_k=2,
        )
        display_report(report_log)

        # =====================================================================
        # Demonstration 2: Intelligent Test-Failure Investigation
        # =====================================================================
        print_banner("2. Intelligent Test-Failure Investigation")
        test_workflow = TestFailureInvestigationWorkflow(pipeline)
        pytest_output = (
            "FAILED tests/test_runner.py::test_connect_backend - ConnectionError: [Errno 111] Connection refused to redis://127.0.0.1:6379\n"
            "assert client.ping() is True\n"
            "ConnectionError: Connection refused\n"
        )
        report_test = test_workflow.run_investigation(
            failure_input=pytest_output,
            test_name="tests/test_runner.py::test_connect_backend",
            top_k=2,
        )
        display_report(report_test)

        # =====================================================================
        # Demonstration 3: Source-Code Understanding
        # =====================================================================
        print_banner("3. Source-Code Understanding")
        code_workflow = CodeUnderstandingWorkflow(pipeline)
        report_code = code_workflow.run_investigation(
            question="How does AuthService sign and decode user tokens, and what exception is thrown on expiry?",
            file_type="python",
            top_k=2,
        )
        display_report(report_code)

        # =====================================================================
        # Demonstration 4: Knowledge-Grounded Debugging Assistant
        # =====================================================================
        print_banner("4. Knowledge-Grounded Debugging Assistant")
        debug_workflow = DebuggingAssistantWorkflow(pipeline)
        problem_desc = "Users report intermittent 401 Session expired errors and CI tests fail on cache ping."
        context_hint = "ConnectionRefusedError on 127.0.0.1:6379; AuthService token expiration_minutes = 60"
        report_debug = debug_workflow.run_investigation(
            problem_description=problem_desc,
            relevant_context=context_hint,
            top_k=3,
        )
        display_report(report_debug)

    print("\n" + "=" * 80)
    print("Phase 7.5 All Four Demonstrations Completed Successfully!")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoOps Practical RAG Demonstrations")
    parser.add_argument("--provider", type=str, default=None, help="Optional live provider (openai, anthropic, gemini, ollama)")
    args = parser.parse_args()

    run_demonstrations(args.provider)
