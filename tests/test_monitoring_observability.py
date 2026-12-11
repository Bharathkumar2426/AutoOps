"""test_monitoring_observability.py - Phase 13.3 Continuous Monitoring & Observability Tests.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.3)
"""

import logging
from pathlib import Path
import time
from typing import Generator

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from backend.db.models import MonitoringIncident, MonitoringSnapshot, ProjectMember, User
from backend.logging import SanitizingFormatter
from backend.monitoring.collector import MetricsCollector
from backend.monitoring.monitor import ContinuousMonitorLoop, ContinuousMonitorService
from backend.security.tokens import clear_revoked_access_tokens

_TEST_JWT_SECRET = "TestOnlySecretKey_Phase133_Monitor_123456"


@pytest.fixture
def mon_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    clear_revoked_access_tokens()
    db_file = tmp_path / "mon_test.db"
    settings = BackendSettings(
        environment=EnvironmentType.TESTING,
        database_url=f"sqlite:///{db_file.as_posix()}",
        jwt_secret_key=_TEST_JWT_SECRET,
        default_llm_provider="mock",
        monitoring_enabled=True,
        monitoring_interval_seconds=1.0,
        monitoring_error_rate_threshold=0.10,
        monitoring_p95_latency_ms_threshold=500.0,
        monitoring_slow_request_ms=200.0,
    )
    app = create_app(settings=settings)
    app.state.db_manager.init_db()
    with TestClient(app) as client:
        yield client
    clear_revoked_access_tokens()


def _register_and_login(client: TestClient, email: str) -> str:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPass123!", "display_name": "Mon User"},
    )
    assert reg.status_code in (200, 201), reg.text
    login = client.post("/api/v1/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text
    return login.json()["access_token"]


def test_metrics_collector_aggregation_and_slow_requests():
    collector = MetricsCollector(max_samples=100, slow_request_ms=250.0)
    collector.record_request("GET", "/api/v1/health", 200, 12.5, "req_1")
    collector.record_request("GET", "/api/v1/projects", 200, 30.0, "req_2")
    collector.record_request("POST", "/api/v1/tasks", 500, 320.0, "req_3")
    collector.record_request("GET", "/api/v1/missing", 404, 15.0, "req_4")

    snap = collector.snapshot()
    assert snap["total_requests"] == 4
    assert snap["error_5xx_count"] == 1
    assert snap["error_4xx_count"] == 1
    assert snap["error_rate"] == 0.25
    assert snap["status_distribution"] == {"2xx": 2, "3xx": 0, "4xx": 1, "5xx": 1}
    assert snap["slow_requests_count"] == 1
    assert snap["recent_slow_requests"][0]["request_id"] == "req_3"
    assert snap["p95_latency_ms"] >= snap["p50_latency_ms"]


def test_sanitizing_formatter_redacts_pats_jwts_and_db_passwords():
    fmt = SanitizingFormatter("%(levelname)s %(message)s")
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=(
            "pat=github_pat_11ABCDEF1234567890_secret "
            "classic=ghp_1234567890abcdefghij "
            "db=postgresql+psycopg2://autoops:SuperSecretPass@db:5432/autoops "
            "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1MSJ9.signaturepart12345"
        ),
        args=(),
        exc_info=None,
    )
    rendered = fmt.format(record)
    assert "github_pat_" not in rendered
    assert "ghp_" not in rendered
    assert "SuperSecretPass" not in rendered
    assert "signaturepart12345" not in rendered
    assert "[REDACTED_TOKEN]" in rendered
    assert "[REDACTED_JWT]" in rendered


def test_threshold_evaluation_deduplication_and_recovery(mon_client: TestClient):
    collector = MetricsCollector(slow_request_ms=200.0)
    # Feed 5 failing requests -> 100% error rate > 10% threshold
    for i in range(5):
        collector.record_request("GET", "/api/v1/fail", 500, 600.0, f"req_err_{i}")

    with mon_client.app.state.db_manager.session_scope() as db:
        svc = ContinuousMonitorService(
            session=db,
            settings=mon_client.app.state.settings,
            collector=collector,
            app_state=mon_client.app.state,
        )
        res1 = svc.evaluate_once(persist_snapshot=True)
        assert res1["overall_status"] == "degraded"

        # Second evaluation under same breach must increment occurrence_count, NOT duplicate open incident
        res2 = svc.evaluate_once(persist_snapshot=True)
        assert res2["overall_status"] == "degraded"

        open_err = db.query(MonitoringIncident).filter(
            MonitoringIncident.component == "api",
            MonitoringIncident.metric_name == "error_rate",
            MonitoringIncident.status == "open",
        ).all()
        assert len(open_err) == 1
        assert open_err[0].occurrence_count == 2

    # Feed 100 fast 200 responses -> error rate drops below 10% and p95 drops below 500ms -> recovery
    for i in range(100):
        collector.record_request("GET", "/api/v1/ok", 200, 10.0, f"req_ok_{i}")

    with mon_client.app.state.db_manager.session_scope() as db:
        svc = ContinuousMonitorService(
            session=db,
            settings=mon_client.app.state.settings,
            collector=collector,
            app_state=mon_client.app.state,
        )
        res3 = svc.evaluate_once(persist_snapshot=True)
        assert res3["overall_status"] == "healthy"
        resolved = db.query(MonitoringIncident).filter(
            MonitoringIncident.component == "api",
            MonitoringIncident.metric_name == "error_rate",
        ).one()
        assert resolved.status == "resolved"
        assert resolved.resolved_at is not None


def test_monitoring_api_auth_rbac_and_project_isolation(mon_client: TestClient):
    assert "13.3" in mon_client.get("/api/v1/status").json()["completed_phases"]

    owner_tok = _register_and_login(mon_client, "mon_owner@autoops.local")
    viewer_tok = _register_and_login(mon_client, "mon_viewer@autoops.local")
    outsider_tok = _register_and_login(mon_client, "mon_outsider@autoops.local")
    owner_hdr = {"Authorization": f"Bearer {owner_tok}"}
    viewer_hdr = {"Authorization": f"Bearer {viewer_tok}"}
    outsider_hdr = {"Authorization": f"Bearer {outsider_tok}"}

    proj_a = mon_client.post("/api/v1/projects", json={"name": "Mon Project A"}, headers=owner_hdr).json()["id"]
    proj_b = mon_client.post("/api/v1/projects", json={"name": "Mon Project B"}, headers=outsider_hdr).json()["id"]

    with mon_client.app.state.db_manager.session_scope() as db:
        vu = db.query(User).filter(User.email == "mon_viewer@autoops.local").one()
        db.add(ProjectMember(project_id=proj_a, user_id=vu.id, role="viewer"))
        db.add(
            MonitoringIncident(
                project_id=proj_b,
                component="executor",
                metric_name="project_b_only",
                severity="warning",
                status="open",
                title="Project B Secret Incident",
                description="Should not leak to Project A",
            )
        )

    # Unauthenticated rejected
    assert mon_client.get(f"/api/v1/projects/{proj_a}/monitoring/overview").status_code == 401
    # Outsider IDOR rejected
    assert mon_client.get(f"/api/v1/projects/{proj_a}/monitoring/overview", headers=outsider_hdr).status_code == 403
    assert mon_client.get(f"/api/v1/projects/{proj_a}/monitoring/incidents", headers=outsider_hdr).status_code == 403

    # Viewer can read overview & incidents, but cannot trigger evaluation
    assert mon_client.get(f"/api/v1/projects/{proj_a}/monitoring/overview", headers=viewer_hdr).status_code == 200
    assert mon_client.post(f"/api/v1/projects/{proj_a}/monitoring/evaluate", headers=viewer_hdr).status_code == 403

    # Owner triggers evaluation & retrieves overview with correlation header
    ev = mon_client.post(
        f"/api/v1/projects/{proj_a}/monitoring/evaluate",
        headers={**owner_hdr, "X-Request-ID": "req_trace_133"},
    )
    assert ev.status_code == 200, ev.text
    assert ev.headers.get("X-Request-ID") == "req_trace_133"
    assert ev.json()["evaluated"] is True

    ov = mon_client.get(f"/api/v1/projects/{proj_a}/monitoring/overview", headers=owner_hdr)
    assert ov.status_code == 200, ov.text
    payload = ov.json()
    assert payload["dependencies"]["database_ok"] is True
    assert payload["api_metrics"]["total_requests"] >= 1
    assert all(i["project_id"] != proj_b for i in payload["incidents"])


def test_monitoring_loop_lifecycle_and_graceful_shutdown(mon_client: TestClient):
    loop: ContinuousMonitorLoop = mon_client.app.state.monitor_loop
    assert loop.is_running is True
    time.sleep(1.2)
    with mon_client.app.state.db_manager.session_scope() as db:
        snap_count = db.query(MonitoringSnapshot).count()
        assert snap_count >= 1
    loop.stop(timeout=2.0)
    assert loop.is_running is False
