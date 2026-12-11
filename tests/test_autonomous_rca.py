"""test_autonomous_rca.py - Phase 13.5 Autonomous Investigation & Root-Cause Analysis Tests.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.5)
"""

from pathlib import Path
import time
from typing import Generator

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from backend.db.models import LogEntry, MonitoringIncident, MonitoringSnapshot, PerformanceTestRun
from backend.security.tokens import clear_revoked_access_tokens

_TEST_JWT_SECRET = "TestOnlySecretKey_Phase135_RCA_123456"


@pytest.fixture
def rca_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    clear_revoked_access_tokens()
    db_file = tmp_path / "rca_test.db"
    settings = BackendSettings(
        environment=EnvironmentType.TESTING,
        database_url=f"sqlite:///{db_file.as_posix()}",
        jwt_secret_key=_TEST_JWT_SECRET,
        default_llm_provider="mock",
        monitoring_enabled=False,
    )
    app = create_app(settings=settings)
    app.state.db_manager.init_db()
    with TestClient(app) as client:
        yield client
    clear_revoked_access_tokens()


def _register_and_login(client: TestClient, email: str) -> str:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPass123!", "display_name": "RCA User"},
    )
    assert reg.status_code in (200, 201), reg.text
    login = client.post("/api/v1/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text
    return login.json()["access_token"]


def test_autonomous_rca_correlation_ranking_timeline_and_isolation(rca_client: TestClient):
    assert "13.5" in rca_client.get("/api/v1/status").json()["completed_phases"]

    owner_tok = _register_and_login(rca_client, "rca_owner@autoops.local")
    outsider_tok = _register_and_login(rca_client, "rca_outsider@autoops.local")
    hdr = {"Authorization": f"Bearer {owner_tok}"}
    outsider_hdr = {"Authorization": f"Bearer {outsider_tok}"}

    proj_a = rca_client.post("/api/v1/projects", json={"name": "RCA Project A"}, headers=hdr).json()["id"]
    proj_b = rca_client.post("/api/v1/projects", json={"name": "RCA Project B"}, headers=outsider_hdr).json()["id"]

    # Seed Project A with correlated DB logs, API latency incident, and passing perf test (contradicting evidence)
    with rca_client.app.state.db_manager.session_scope() as db:
        db.add(
            LogEntry(
                project_id=proj_a,
                source_name="app.log",
                source_type="application",
                severity="ERROR",
                service_name="db",
                request_id="req_rca_1",
                category="database",
                signature_hash="sig_db_1",
                normalized_signature="OperationalError: pool exhausted",
                message="OperationalError: connection pool exhausted in db_pool.py",
                confidence=0.9,
                metadata_json={},
            )
        )
        db.add(
            LogEntry(
                project_id=proj_a,
                source_name="app.log",
                source_type="application",
                severity="ERROR",
                service_name="gateway",
                request_id="req_rca_2",
                category="timeout",
                signature_hash="sig_net_1",
                normalized_signature="ReadTimeout: upstream timed out",
                message="ReadTimeout: upstream gateway timed out after 5000ms",
                confidence=0.85,
                metadata_json={},
            )
        )
        db.add(
            MonitoringIncident(
                project_id=proj_a,
                component="database",
                metric_name="database_connectivity",
                severity="critical",
                status="open",
                title="Database pool saturation",
                description="DB pool check failed.",
                occurrence_count=3,
                metadata_json={},
            )
        )
        db.add(
            MonitoringSnapshot(
                overall_status="degraded",
                request_count=20,
                error_rate=0.15,
                p95_latency_ms=420.0,
                db_ok=False,
                db_latency_ms=None,
                active_runs=1,
            )
        )
        db.add(
            PerformanceTestRun(
                project_id=proj_a,
                target_url="/api/v1/health",
                target_type="internal_health",
                status="completed",
                total_requests=10,
                concurrency=2,
                timeout_seconds=5.0,
                max_duration_seconds=15.0,
                completed_requests=10,
                failed_requests=0,
                error_rate=0.0,
                throughput_rps=50.0,
                avg_latency_ms=5.0,
                p50_latency_ms=4.0,
                p95_latency_ms=8.0,
                p99_latency_ms=9.0,
                findings=[],
            )
        )

    # Trigger investigation on Project A task
    task_id = rca_client.post(
        f"/api/v1/projects/{proj_a}/tasks",
        json={
            "title": "Investigate DB pool and gateway timeouts",
            "description": "Correlate db pool errors and timeouts",
            "task_type": "debugging",
            "priority": "high",
        },
        headers=hdr,
    ).json()["id"]

    inv = rca_client.post(f"/api/v1/tasks/{task_id}/investigate", json={}, headers=hdr)
    assert inv.status_code == 202
    run_id = inv.json()["id"]
    for _ in range(100):
        r = rca_client.get(f"/api/v1/runs/{run_id}", headers=hdr).json()
        if r["execution_status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    reports = rca_client.get(f"/api/v1/tasks/{task_id}/reports", headers=hdr).json()
    assert len(reports) == 1
    auto_rca = reports[0]["report_metadata"]["autonomous_rca"]

    # Multiple hypotheses ranked, with database highest and contradicting evidence tracked
    hyps = auto_rca["ranked_hypotheses"]
    assert len(hyps) >= 2
    assert hyps[0]["category"] == "database"
    assert len(hyps[0]["supporting_evidence"]) >= 2
    net_hyp = next(h for h in hyps if h["category"] == "network_latency")
    assert len(net_hyp["contradicting_evidence"]) >= 1

    # Chronological timeline & prioritized safety-classified recommendations
    assert len(auto_rca["timeline"]) >= 3
    assert any(rec["safety_classification"] == "safe_diagnostic" for rec in auto_rca["prioritized_recommendations"])
    assert any(rec["safety_classification"] == "potentially_disruptive" for rec in auto_rca["prioritized_recommendations"])

    # Project B autonomous summary is isolated and reports insufficient evidence (cannot see Project A data!)
    assert rca_client.get(f"/api/v1/projects/{proj_a}/investigations/autonomous-summary", headers=outsider_hdr).status_code == 403
    sum_b = rca_client.get(f"/api/v1/projects/{proj_b}/investigations/autonomous-summary", headers=outsider_hdr)
    assert sum_b.status_code == 200
    rca_b = sum_b.json()["autonomous_rca"]
    assert rca_b["ranked_hypotheses"][0]["category"] == "insufficient_evidence"
    assert rca_b["correlated_signals"]["log_errors_count"] == 0
