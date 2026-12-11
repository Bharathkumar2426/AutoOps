"""test_phase13_7_e2e_workflows.py - Phase 13.7 Unified End-to-End Platform Validation.

AutoOps AI - Intelligent Software Engineering Platform (Phase 13.7)

Validates Workflows A through E in an isolated temporary environment:
- Workflow A: Repository intelligence (GitHub connect, discover, ingest, RAG retrieval)
- Workflow B: Website intelligence (register, SSRF-safe crawl, pages, RAG retrieval)
- Workflow C: Monitoring & log intelligence (ingest logs, error groups, anomalies, evaluate, perf test)
- Workflow D: Autonomous investigation & RCA (correlated evidence, timeline, ranked hypotheses)
- Workflow E: Autonomous remediation (propose, validate, approve, apply, rollback, audit trail)
"""

from pathlib import Path
import time
from typing import Generator, Tuple

from fastapi import Depends
import pytest
from starlette.testclient import TestClient

from backend.api.v1.github import _get_github_service
from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from backend.db.models import AuditEvent
from backend.dependencies import get_app_settings, get_db
from backend.security.tokens import clear_revoked_access_tokens
from backend.workflows.github_ingestion_service import GitHubRepositoryService
from backend.workflows.website_analysis_service import WebsiteAnalysisService
from tests.test_github_repository_ingestion import MockGitHubTransport
from tests.test_website_analysis import MockWebsiteTransport, _public_dns_resolver

_TEST_JWT_SECRET = "TestOnlySecretKey_Phase137_UnifiedE2E_123456"
_TEST_ENC_KEY = "TestOnlyEncryptionKey_Phase137_32Bytes!!"


@pytest.fixture
def e2e_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[Tuple[TestClient, Path], None, None]:
    clear_revoked_access_tokens()
    db_file = tmp_path / "e2e_unified.db"
    rag_dir = tmp_path / "rag_indexes"
    ws_dir = tmp_path / "e2e_workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "db_pool.py").write_text(
        "def connect_db(timeout=None):\n    return timeout\n",
        encoding="utf-8",
    )

    settings = BackendSettings(
        environment=EnvironmentType.TESTING,
        database_url=f"sqlite:///{db_file.as_posix()}",
        jwt_secret_key=_TEST_JWT_SECRET,
        encryption_key=_TEST_ENC_KEY,
        rag_index_root=str(rag_dir),
        default_llm_provider="mock",
        monitoring_enabled=False,
        website_domain_delay_seconds=0.0,
    )

    gh_transport = MockGitHubTransport()
    web_transport = MockWebsiteTransport()

    from backend.workflows import website_analysis_service as was_mod

    orig_web_init = WebsiteAnalysisService.__init__

    def _patched_web_init(self, session, settings, transport=None, resolver=None):
        orig_web_init(
            self,
            session=session,
            settings=settings,
            transport=transport or web_transport,
            resolver=resolver or _public_dns_resolver,
        )

    monkeypatch.setattr(was_mod.WebsiteAnalysisService, "__init__", _patched_web_init)

    app = create_app(settings=settings)
    app.state.db_manager.init_db()

    def _override_gh_service(
        db=Depends(get_db),
        cfg=Depends(get_app_settings),
    ):
        return GitHubRepositoryService(session=db, settings=cfg, transport=gh_transport)

    app.dependency_overrides[_get_github_service] = _override_gh_service

    with TestClient(app) as client:
        yield client, ws_dir
    clear_revoked_access_tokens()


def test_unified_platform_workflows_a_through_e(e2e_env: Tuple[TestClient, Path]):
    client, ws_dir = e2e_env

    assert "13.7" in client.get("/api/v1/status").json()["completed_phases"]
    assert client.get("/api/v1/ready").status_code == 200

    # Register & authenticate
    assert client.post(
        "/api/v1/auth/register",
        json={"email": "e2e@autoops.local", "password": "StrongPass123!", "display_name": "E2E Lead"},
    ).status_code in (200, 201)
    tok = client.post(
        "/api/v1/auth/login",
        json={"email": "e2e@autoops.local", "password": "StrongPass123!"},
    ).json()["access_token"]
    hdr = {"Authorization": f"Bearer {tok}"}

    # Create project & local authorized workspace
    proj_id = client.post("/api/v1/projects", json={"name": "Unified E2E Project"}, headers=hdr).json()["id"]
    ws_id = client.post(
        f"/api/v1/projects/{proj_id}/workspaces",
        json={"name": "E2E Workspace", "configuration": {"root_path": str(ws_dir)}},
        headers=hdr,
    ).json()["id"]

    # Workflow A: Repository intelligence
    assert client.post(
        "/api/v1/github/connect",
        json={"access_token": "github_pat_e2e_valid_123456"},
        headers=hdr,
    ).status_code == 200
    repo_id = client.post(
        f"/api/v1/projects/{proj_id}/repositories",
        json={"full_name": "acme/payment-service", "branch": "main"},
        headers=hdr,
    ).json()["id"]
    ing_repo = client.post(f"/api/v1/projects/{proj_id}/repositories/{repo_id}/ingest", headers=hdr)
    assert ing_repo.status_code == 200
    assert ing_repo.json()["ingestion_status"] == "completed"

    # Workflow B: Website intelligence
    site_id = client.post(
        f"/api/v1/projects/{proj_id}/websites",
        json={"url": "https://acme.example.com"},
        headers=hdr,
    ).json()["id"]
    web_run_id = client.post(f"/api/v1/projects/{proj_id}/websites/{site_id}/analyze", headers=hdr).json()["id"]
    for _ in range(100):
        wr = client.get(f"/api/v1/projects/{proj_id}/websites/{site_id}/analyses/{web_run_id}", headers=hdr).json()
        if wr["status"] in ("completed", "failed"):
            assert wr["status"] == "completed"
            break
        time.sleep(0.05)

    # Workflow C: Monitoring & log intelligence
    assert client.post(
        f"/api/v1/projects/{proj_id}/logs/ingest",
        json={
            "entries": [
                "2026-12-11 12:00:01 [ERROR] [db] [req=req_e2e_1] OperationalError: connection pool exhausted in db_pool.py",
                "2026-12-11 12:00:02 [ERROR] [db] [req=req_e2e_2] OperationalError: connection pool exhausted in db_pool.py",
                "2026-12-11 12:00:03 [ERROR] [db] [req=req_e2e_3] OperationalError: connection pool exhausted in db_pool.py",
            ]
        },
        headers=hdr,
    ).status_code == 201
    assert client.post(f"/api/v1/projects/{proj_id}/monitoring/evaluate", headers=hdr).status_code == 200
    assert len(client.get(f"/api/v1/projects/{proj_id}/logs/anomalies", headers=hdr).json()["anomalies"]) >= 1

    # Workflow D: Autonomous investigation & RCA
    task_id = client.post(
        f"/api/v1/projects/{proj_id}/tasks",
        json={
            "title": "Investigate connect_db pool timeout and checkout_payment",
            "description": "db_pool.py timeout=None and OperationalError pool exhausted",
            "task_type": "debugging",
            "priority": "high",
            "workspace_id": ws_id,
        },
        headers=hdr,
    ).json()["id"]
    inv_run_id = client.post(f"/api/v1/tasks/{task_id}/investigate", json={}, headers=hdr).json()["id"]
    for _ in range(100):
        rr = client.get(f"/api/v1/runs/{inv_run_id}", headers=hdr).json()
        if rr["execution_status"] in ("completed", "failed"):
            assert rr["execution_status"] == "completed"
            break
        time.sleep(0.05)

    reports = client.get(f"/api/v1/tasks/{task_id}/reports", headers=hdr).json()
    assert len(reports) == 1
    report = reports[0]
    refs = report["evidence_references"]
    assert any("acme/payment-service@main" in r for r in refs)
    assert any("website:https://acme.example.com/" in r for r in refs)
    assert any(r.startswith("log:") for r in refs)
    assert report["report_metadata"]["autonomous_rca"]["ranked_hypotheses"][0]["category"] == "database"

    # Workflow E: Autonomous remediation (propose -> approve -> apply -> rollback)
    rem = client.post(
        f"/api/v1/projects/{proj_id}/remediations/propose",
        json={"report_id": report["id"], "target_file_path": "db_pool.py", "run_validation_tests": False},
        headers=hdr,
    ).json()
    rem_id = rem["id"]
    assert rem["status"] == "pending_approval"
    assert client.post(
        f"/api/v1/projects/{proj_id}/remediations/{rem_id}/decision",
        json={"decision": "approve"},
        headers=hdr,
    ).status_code == 200
    assert client.post(f"/api/v1/projects/{proj_id}/remediations/{rem_id}/apply", headers=hdr).json()["status"] == "applied"
    assert "timeout=30" in (ws_dir / "db_pool.py").read_text(encoding="utf-8")
    assert client.post(f"/api/v1/projects/{proj_id}/remediations/{rem_id}/rollback", headers=hdr).json()["status"] == "rolled_back"
    assert "timeout=None" in (ws_dir / "db_pool.py").read_text(encoding="utf-8")

    with client.app.state.db_manager.session_scope() as db:
        actions = {e.action for e in db.query(AuditEvent).filter(AuditEvent.project_id == proj_id).all()}
        assert {"remediation.proposed", "remediation.approved", "remediation.applied", "remediation.rolled_back"}.issubset(actions)
