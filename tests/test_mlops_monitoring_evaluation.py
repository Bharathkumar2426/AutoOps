"""test_mlops_monitoring_evaluation.py - Phase 12.4 MLOps Monitoring & Evaluation Tests.

AutoOps AI - Phase 12: Product Integration & Hardening (Subphase 12.4)
"""

from pathlib import Path
from typing import Generator

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from backend.security.tokens import clear_revoked_access_tokens
from backend.workflows.intelligence_service import OperationalIntelligenceService
from backend.workflows.mlops_service import MLOpsQualityThresholds, assess_model_quality


_TEST_JWT_SECRET = "TestOnlySecretKey_Phase124_MLOps_1234567"


@pytest.fixture
def mlops_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    clear_revoked_access_tokens()
    db_file = tmp_path / "mlops.db"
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


def _register_and_login(client: TestClient, email: str) -> str:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPass123!", "display_name": "MLOps User"},
    )
    assert reg.status_code in (200, 201), reg.text
    login = client.post("/api/v1/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text
    return login.json()["access_token"]


# ==============================================================================
# 1. Bounded Monitoring, Quality Degradation & Failure Isolation Unit Tests
# ==============================================================================

def test_bounded_inference_monitoring_and_failure_isolation(monkeypatch: pytest.MonkeyPatch):
    service = OperationalIntelligenceService(max_monitor_samples=10)
    logs = [f"2026-10-16 08:00:{i:02d} [ERROR] Database timeout #{i}" for i in range(15)]

    res = service.analyze_logs(
        log_lines=logs,
        classifier_model="naive_bayes",
        include_anomaly_detection=True,
        confidence_threshold=0.95,  # forces low_confidence / UNKNOWN tracking
    )
    assert res["total_lines"] == 15

    nb_metrics = service.get_model_metrics("naive_bayes")
    assert nb_metrics["inference_count"] == 15
    assert nb_metrics["success_count"] == 15
    assert nb_metrics["failure_count"] == 0
    assert nb_metrics["low_confidence_count"] == 15
    assert nb_metrics["unknown_count"] == 15
    assert nb_metrics["window_sample_count"] == 10  # bounded to max_monitor_samples
    assert nb_metrics["p95_latency_ms"] is not None
    assert "Database timeout" not in str(nb_metrics)  # raw logs never stored

    ae_metrics = service.get_model_metrics("autoencoder")
    assert ae_metrics["inference_count"] == 15
    assert ae_metrics["anomaly_score_stats"] is not None

    # Quality check detects distribution warning (not confirmed drift)
    qual = service.get_model_quality("naive_bayes")
    assert qual["overall_status"] == "distribution_warning"
    assert qual["evaluation_status"] == "missing_evaluation_data"
    assert len(qual["prediction_distribution_warnings"]) == 1

    # Monitoring failure must NOT break inference
    def _broken_monitor(**_kwargs):
        raise RuntimeError("Simulated monitor failure")

    monkeypatch.setattr(service._monitor, "record_inference", _broken_monitor)
    safe_res = service.analyze_logs(
        log_lines=["2026-10-16 08:00:01 [ERROR] Database connection timeout"],
        classifier_model="naive_bayes",
    )
    assert safe_res["items"][0]["classification"]["status"] == "SUCCESS"


def test_quality_degradation_classifications(tmp_path: Path):
    # 1. Operational failure on missing artifacts
    missing_svc = OperationalIntelligenceService(artifact_root=tmp_path / "missing")
    qual_missing = missing_svc.get_model_quality("naive_bayes")
    assert qual_missing["overall_status"] == "operational_failure"

    # 2. Confirmed evaluation degradation from comparable evaluation runs
    qual_deg = assess_model_quality(
        lifecycle_record={"model_id": "naive_bayes", "active_version": "1.0.0", "artifacts_ready": True, "lifecycle_status": "READY"},
        runtime_metrics={"inference_count": 2, "failure_rate": 0.0, "low_confidence_rate": 0.0, "p95_latency_ms": 5.0},
        evaluation_history=[
            {"id": "run-new", "aggregate_metrics": {"accuracy": 0.70, "macro_f1": 0.65}},
            {"id": "run-old", "aggregate_metrics": {"accuracy": 0.92, "macro_f1": 0.90}},
        ],
        thresholds=MLOpsQualityThresholds(max_evaluation_metric_drop=0.05),
    )
    assert qual_deg["overall_status"] == "confirmed_evaluation_degradation"
    assert qual_deg["evaluation_status"] == "evaluated"
    assert len(qual_deg["confirmed_evaluation_degradation"]) >= 1


# ==============================================================================
# 2. MLOps API Persistence, Reproducibility, Comparison & RBAC Tests
# ==============================================================================

def test_mlops_apis_evaluation_persistence_and_rbac(mlops_client: TestClient):
    # Unauthenticated rejected
    assert mlops_client.get("/api/v1/intelligence/models/naive_bayes/metrics").status_code == 401

    owner_tok = _register_and_login(mlops_client, "mlops_owner@autoops.local")
    outsider_tok = _register_and_login(mlops_client, "mlops_outsider@autoops.local")
    owner_hdr = {"Authorization": f"Bearer {owner_tok}"}
    outsider_hdr = {"Authorization": f"Bearer {outsider_tok}"}

    # Status includes 12.4
    st = mlops_client.get("/api/v1/status")
    assert st.status_code == 200
    assert "12.4" in st.json()["completed_phases"]

    proj_id = mlops_client.post("/api/v1/projects", json={"name": "MLOps Proj"}, headers=owner_hdr).json()["id"]

    # Run inference first (Phase 12.2 compatibility + populates monitor)
    inf = mlops_client.post(
        f"/api/v1/projects/{proj_id}/intelligence/analyze-logs",
        json={
            "log_lines": ["2026-10-16 08:00:01 [ERROR] Database connection timeout after 30s"],
            "classifier_model": "naive_bayes",
            "include_anomaly_detection": True,
        },
        headers=owner_hdr,
    )
    assert inf.status_code == 200

    metrics_resp = mlops_client.get("/api/v1/intelligence/models/naive_bayes/metrics", headers=owner_hdr)
    assert metrics_resp.status_code == 200
    assert metrics_resp.json()["inference_count"] >= 1

    # Evaluate and persist real model evaluation runs (classification + autoencoder)
    eval1 = mlops_client.post(
        f"/api/v1/projects/{proj_id}/intelligence/models/naive_bayes/evaluate",
        json={
            "dataset_ref": "smoke-set-v1",
            "cases": [
                {"text": "2026-10-16 08:00:01 [ERROR] Database connection timeout", "expected_label": "ERROR"},
                {"text": "2026-10-16 08:00:02 [INFO] Service started cleanly", "expected_label": "INFO"},
            ],
        },
        headers=owner_hdr,
    )
    assert eval1.status_code == 201, eval1.text
    eval1_data = eval1.json()
    assert eval1_data["model_version"] == "1.0.0"
    assert eval1_data["reproducibility"]["original_training_data_available"] is False

    eval2 = mlops_client.post(
        f"/api/v1/projects/{proj_id}/intelligence/models/naive_bayes/evaluate",
        json={
            "dataset_ref": "smoke-set-v2",
            "cases": [
                {"text": "2026-10-16 08:00:01 [ERROR] Database connection timeout", "expected_label": "ERROR"},
            ],
        },
        headers=owner_hdr,
    )
    assert eval2.status_code == 201
    eval2_data = eval2.json()

    # Autoencoder evaluation
    ae_eval = mlops_client.post(
        f"/api/v1/projects/{proj_id}/intelligence/models/autoencoder/evaluate",
        json={"dataset_ref": "ae-smoke", "cases": [{"text": "2026-10-16 08:00:01 [INFO] Routine health check"}]},
        headers=owner_hdr,
    )
    assert ae_eval.status_code == 201
    assert "mean_reconstruction_mse" in ae_eval.json()["aggregate_metrics"]

    # Retrieve persisted history & compare
    hist = mlops_client.get(
        f"/api/v1/projects/{proj_id}/intelligence/models/naive_bayes/evaluations",
        headers=owner_hdr,
    )
    assert hist.status_code == 200
    assert len(hist.json()) == 2

    cmp_resp = mlops_client.get(
        f"/api/v1/projects/{proj_id}/intelligence/models/naive_bayes/evaluations/compare",
        params={"baseline_id": eval1_data["id"], "candidate_id": eval2_data["id"]},
        headers=owner_hdr,
    )
    assert cmp_resp.status_code == 200
    assert "metric_deltas" in cmp_resp.json()

    # Quality endpoint with project_id includes evaluation history
    qual = mlops_client.get(
        "/api/v1/intelligence/models/naive_bayes/quality",
        params={"project_id": proj_id},
        headers=owner_hdr,
    )
    assert qual.status_code == 200
    assert qual.json()["evaluation_status"] == "evaluated"

    # Cross-project IDOR rejected
    assert mlops_client.get(
        f"/api/v1/projects/{proj_id}/intelligence/models/naive_bayes/evaluations",
        headers=outsider_hdr,
    ).status_code == 403
    assert mlops_client.post(
        f"/api/v1/projects/{proj_id}/intelligence/models/naive_bayes/evaluate",
        json={"cases": [{"text": "test"}]},
        headers=outsider_hdr,
    ).status_code == 403
