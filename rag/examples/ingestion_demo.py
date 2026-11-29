"""ingestion_demo.py - Practical AutoOps Knowledge Source Ingestion Demonstration.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.1)

Demonstrates ingestion of representative AutoOps engineering knowledge sources:
1. Project Documentation (.md)
2. Source Code (.py)
3. Configuration Documentation (.yaml)
4. Historical Logs (.log)
5. Test Execution Reports (.txt)
6. Technical Troubleshooting Guide (.md)
7. Secret File (.env) -> Verified Excluded by SecurityValidator
"""

import sys
import os
import tempfile
import shutil

# Ensure repository root is on sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rag.ingestion.pipeline import KnowledgeIngestionPipeline
from rag.ingestion.security import SecurityValidator
from rag.ingestion.report import IngestionReport


def create_sample_autoops_knowledge_base(target_dir: str) -> dict:
    """Creates a realistic, safe collection of AutoOps knowledge assets."""
    files_created = {}

    # 1. Project Documentation
    doc_path = os.path.join(target_dir, "architecture_overview.md")
    with open(doc_path, "w", encoding="utf-8") as f:
        f.write(
            "# AutoOps Architecture Overview\n\n"
            "## 1. System Topology\n"
            "AutoOps integrates an LLM application layer with an automated ML/DL triage pipeline.\n\n"
            "## 2. Knowledge Retrieval\n"
            "The RAG subsystem ingests telemetry, codebases, and troubleshooting runbooks.\n"
        )
    files_created["documentation"] = doc_path

    # 2. Source Code
    code_path = os.path.join(target_dir, "db_session.py")
    with open(code_path, "w", encoding="utf-8") as f:
        f.write(
            "import os\n"
            "from typing import Optional\n\n"
            "class DatabaseSessionManager:\n"
            "    def __init__(self, pool_size: int = 10):\n"
            "        self.pool_size = pool_size\n"
            "        self.active_connections = 0\n\n"
            "    def acquire(self) -> bool:\n"
            "        if self.active_connections >= self.pool_size:\n"
            "            raise ConnectionError('Connection pool exhausted')\n"
            "        self.active_connections += 1\n"
            "        return True\n"
        )
    files_created["source_code"] = code_path

    # 3. Configuration File
    config_path = os.path.join(target_dir, "service_config.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(
            "service:\n"
            "  name: autoops-analytics\n"
            "  port: 8080\n"
            "  workers: 4\n"
            "database:\n"
            "  host: localhost\n"
            "  port: 5432\n"
            "  pool_timeout: 5.0\n"
        )
    files_created["configuration"] = config_path

    # 4. Historical Error Logs
    log_path = os.path.join(target_dir, "postgres_outage.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(
            "[2026-11-28 14:00:01] [ERROR] psycopg2.OperationalError: Connection refused\n"
            "Traceback (most recent call last):\n"
            '  File "services/db.py", line 42, in connect\n'
            "    conn = psycopg2.connect(host='localhost', port=5432)\n"
            "psycopg2.OperationalError: [Errno 111] Connection refused\n"
        )
    files_created["logs"] = log_path

    # 5. Test Execution Report
    test_path = os.path.join(target_dir, "pytest_summary.txt")
    with open(test_path, "w", encoding="utf-8") as f:
        f.write(
            "============================= test session starts =============================\n"
            "platform win32 -- Python 3.12.10, pytest-9.2.0\n"
            "collected 337 items\n"
            "PASSED tests/test_llm_applications.py\n"
            "============================= 337 passed in 5.24s =============================\n"
        )
    files_created["test_report"] = test_path

    # 6. Technical Troubleshooting Runbook
    runbook_path = os.path.join(target_dir, "connection_pool_runbook.md")
    with open(runbook_path, "w", encoding="utf-8") as f:
        f.write(
            "# Runbook: Diagnosing Connection Pool Exhaustion\n\n"
            "### Verification Checklist\n"
            "1. Run `SELECT count(*) FROM pg_stat_activity WHERE state = 'active';`\n"
            "2. Inspect unclosed context managers in session handlers.\n"
            "3. Verify connection pool max_size in service_config.yaml.\n"
        )
    files_created["runbook"] = runbook_path

    # 7. Prohibited Secret File (to verify security exclusion)
    secret_path = os.path.join(target_dir, ".env")
    with open(secret_path, "w", encoding="utf-8") as f:
        f.write("DATABASE_PASSWORD=super_secret_credentials_do_not_ingest\n")
    files_created["secret"] = secret_path

    return files_created


def run_ingestion_demo() -> IngestionReport:
    """Executes the complete AutoOps knowledge source ingestion demonstration."""
    print("=" * 80)
    print("AutoOps AI - Phase 7.1 Knowledge Ingestion Demonstration")
    print("=" * 80)

    temp_dir = tempfile.mkdtemp(prefix="autoops_rag_demo_")
    try:
        sample_files = create_sample_autoops_knowledge_base(temp_dir)
        print(f"Created {len(sample_files)} sample AutoOps knowledge assets in temporary workspace.\n")

        # Initialize pipeline with security boundaries anchored to temp_dir
        validator = SecurityValidator(authorized_roots=[temp_dir])
        pipeline = KnowledgeIngestionPipeline(security_validator=validator)

        # Ingest entire directory
        report = pipeline.ingest_directory(temp_dir, recursive=True)

        print(report.summary())
        print("-" * 80)
        print("Ingested Documents:")
        for doc in report.documents:
            print(f"  * [{doc.file_type}] {doc.source_name} ({doc.word_count} words, ID: {doc.document_id})")

        print("\nSecurity Exclusion Verifications:")
        for skipped in report.skipped_files:
            print(f"  * Skipped file: {os.path.basename(skipped['path'])} -> {skipped['reason']}")

        print("=" * 80)
        return report
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    run_ingestion_demo()
