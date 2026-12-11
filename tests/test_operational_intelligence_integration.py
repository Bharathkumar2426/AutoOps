"""test_operational_intelligence_integration.py - Phase 12.2 ML/DL/NLP Operational Integration Tests.

AutoOps AI - Phase 12: Product Integration & Hardening (Subphase 12.2)
"""

from pathlib import Path
import time
from typing import Generator

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from backend.security.tokens import clear_revoked_access_tokens
from backend.workflows.intelligence_service import OperationalIntelligenceService


_TEST_JWT_SECRET = "TestOnlySecretKey_Phase122_Intel_123456789"


@pytest.fixture
def intel_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    clear_revoked_access_tokens()
    db_file = tmp_path / "intel_test.db"
    settings = BackendSettings(
        environment=EnvironmentType.TESTING,
        database_url=f"sqlite:///{db_file.as_posix()}",
        jwt_secret_key=_TEST_JWT_SECRET,
        default_llm_provider="mock",
    )
    app = create_app(settings=settings)
    app.state.db_manager.init_db()
    with TestClient(app) as client:
        yield client
    clear_revoked_access_tokens()


def _register_and_login(client: TestClient, email: str, password: str = "StrongPass123!") -> str:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "display_name": "Intel User"},
    )
    assert reg.status_code in (200, 201), reg.text
    login = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200, login.text
    return login.json()["access_token"]


# ==============================================================================
# 1. Real Artifact & Service-Level Integration Tests
# ==============================================================================

def test_real_model_registry_health_and_all_classifiers():
    service = OperationalIntelligenceService()
    health = service.get_models_health()
    assert health["all_ready"] is True
    for key in ("naive_bayes", "mlp", "lstm", "autoencoder"):
        assert health["models"][key]["is_ready"] is True
        assert health["models"][key]["status"] == "READY"

    sample_logs = [
        "2026-10-16 08:00:01 [ERROR] Database connection timeout after 30s at db_pool.py:42",
        "2026-10-16 08:00:02 [INFO] Health check succeeded",
    ]
    for model_name in ("naive_bayes", "mlp", "lstm"):
        res = service.analyze_logs(
            log_lines=sample_logs,
            classifier_model=model_name,
            include_anomaly_detection=True,
            confidence_threshold=0.45,
        )
        assert res["classifier_available"] is True
        assert res["anomaly_detector_available"] is True
        assert res["total_lines"] == 2
        assert res["parsed_lines"] == 2
        first = res["items"][0]
        assert first["parsed"]["level"] == "ERROR"
        assert first["rule_based_nlp"]["source"] == "rule_based_nlp"
        assert first["classification"]["source"] == "ml_dl_model"
        assert first["classification"]["status"] == "SUCCESS"
        assert first["anomaly_detection"]["source"] == "ml_dl_model"
        assert first["anomaly_detection"]["status"] == "SUCCESS"


def test_low_confidence_and_missing_artifacts_safe_handling(tmp_path: Path):
    # High confidence threshold forces low-confidence/unknown handling safely
    service = OperationalIntelligenceService()
    res = service.analyze_logs(
        log_lines=["2026-10-16 08:00:01 [ERROR] xyzzy_unseen_token_9999"],
        classifier_model="naive_bayes",
        include_anomaly_detection=True,
        confidence_threshold=0.99,
    )
    cls = res["items"][0]["classification"]
    assert cls["low_confidence"] is True
    assert cls["effective_label"] == "UNKNOWN"

    # Missing artifact root must fail explicitly without random/mock fallback
    missing_service = OperationalIntelligenceService(artifact_root=tmp_path / "nonexistent_artifacts")
    missing_health = missing_service.get_models_health()
    assert missing_health["all_ready"] is False

    missing_res = missing_service.analyze_logs(
        log_lines=["2026-10-16 08:00:01 [ERROR] Database failure"],
        classifier_model="naive_bayes",
        include_anomaly_detection=True,
    )
    assert missing_res["classifier_available"] is False
    assert missing_res["anomaly_detector_available"] is False
    assert missing_res["items"][0]["classification"]["status"] == "UNAVAILABLE"
    assert missing_res["items"][0]["classification"]["effective_label"] == "UNAVAILABLE"
    assert missing_res["items"][0]["anomaly_detection"]["status"] == "UNAVAILABLE"


# ==============================================================================
# 2. Authenticated API, RBAC, Validation & Investigation Enrichment Tests
# ==============================================================================

def test_intelligence_api_auth_rbac_validation_and_inference(intel_client: TestClient):
    # Unauthenticated rejected
    assert intel_client.get("/api/v1/intelligence/models/health").status_code == 401

    owner_tok = _register_and_login(intel_client, "intel_owner@autoops.local")
    outsider_tok = _register_and_login(intel_client, "intel_outsider@autoops.local")
    owner_hdr = {"Authorization": f"Bearer {owner_tok}"}
    outsider_hdr = {"Authorization": f"Bearer {outsider_tok}"}

    # Status reports 12.2
    status_resp = intel_client.get("/api/v1/status")
    assert status_resp.status_code == 200
    assert "12.2" in status_resp.json()["completed_phases"]

    # Models health
    health_resp = intel_client.get("/api/v1/intelligence/models/health", headers=owner_hdr)
    assert health_resp.status_code == 200
    assert health_resp.json()["all_ready"] is True

    proj_id = intel_client.post(
        "/api/v1/projects",
        json={"name": "Intel Project"},
        headers=owner_hdr,
    ).json()["id"]

    # Cross-project IDOR rejected
    idor = intel_client.post(
        f"/api/v1/projects/{proj_id}/intelligence/analyze-logs",
        json={"log_lines": ["2026-10-16 08:00:01 [ERROR] Timeout"]},
        headers=outsider_hdr,
    )
    assert idor.status_code == 403

    # Validation checks
    assert intel_client.post(
        f"/api/v1/projects/{proj_id}/intelligence/analyze-logs",
        json={"log_lines": []},
        headers=owner_hdr,
    ).status_code == 422

    assert intel_client.post(
        f"/api/v1/projects/{proj_id}/intelligence/analyze-logs",
        json={"log_lines": ["   "]},
        headers=owner_hdr,
    ).status_code == 400

    # Real inference via API
    ok = intel_client.post(
        f"/api/v1/projects/{proj_id}/intelligence/analyze-logs",
        json={
            "log_lines": ["2026-10-16 08:00:01 [ERROR] Database connection timeout after 30s"],
            "classifier_model": "mlp",
            "include_anomaly_detection": True,
        },
        headers=owner_hdr,
    )
    assert ok.status_code == 200, ok.text
    data = ok.json()
    assert data["classifier_model"] == "mlp"
    assert data["items"][0]["classification"]["predicted_label"] == "ERROR"
    assert data["items"][0]["rule_based_nlp"]["triage_priority"] in ("P1_CRITICAL", "P2_HIGH", "P3_MEDIUM", "P4_LOW")


def test_investigation_report_enriched_with_ml_nlp_intelligence(intel_client: TestClient):
    tok = _register_and_login(intel_client, "intel_inv@autoops.local")
    hdr = {"Authorization": f"Bearer {tok}"}

    proj_id = intel_client.post("/api/v1/projects", json={"name": "Inv Intel Proj"}, headers=hdr).json()["id"]
    task_id = intel_client.post(
        f"/api/v1/projects/{proj_id}/tasks",
        json={
            "title": "Investigate DB pool timeout",
            "description": "2026-10-16 08:00:01 [ERROR] Database connection timeout after 30s",
            "task_type": "log_analysis",
            "priority": "high",
        },
        headers=hdr,
    ).json()["id"]

    inv = intel_client.post(f"/api/v1/tasks/{task_id}/investigate", json={}, headers=hdr)
    assert inv.status_code == 202
    run_id = inv.json()["id"]

    for _ in range(100):
        r = intel_client.get(f"/api/v1/runs/{run_id}", headers=hdr).json()
        if r["execution_status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    reports = intel_client.get(f"/api/v1/tasks/{task_id}/reports", headers=hdr).json()
    assert len(reports) == 1
    meta = reports[0]["report_metadata"]
    assert "ml_nlp_intelligence" in meta
    assert meta["ml_nlp_intelligence"]["status"] == "completed"
    assert meta["ml_nlp_intelligence"]["classifier_available"] is True
