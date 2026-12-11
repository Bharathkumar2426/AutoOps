"""test_model_lifecycle_management.py - Phase 12.3 Model Lifecycle Management Tests.

AutoOps AI - Phase 12: Product Integration & Hardening (Subphase 12.3)
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
from typing import Generator

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from backend.db.models import User
from backend.security.tokens import clear_revoked_access_tokens

_MODEL_INT_DIR = str(Path(__file__).resolve().parents[1] / "model_integration")
if _MODEL_INT_DIR not in sys.path:
    sys.path.insert(0, _MODEL_INT_DIR)

from artifact_manager import PROJECT_ROOT  # type: ignore  # noqa: E402
from model_registry import ModelLifecycleStatus, ModelRegistry, ModelVersionError  # type: ignore  # noqa: E402


_TEST_JWT_SECRET = "TestOnlySecretKey_Phase123_Lifecycle_12345"


@pytest.fixture
def lifecycle_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    clear_revoked_access_tokens()
    db_file = tmp_path / "lifecycle.db"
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


def _register_and_login(client: TestClient, email: str, role: str = "developer") -> str:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPass123!", "display_name": "Lifecycle User"},
    )
    assert reg.status_code in (200, 201), reg.text
    if role != "developer":
        with client.app.state.db_manager.session_scope() as db:
            user = db.get(User, reg.json()["id"])
            assert user is not None
            user.role = role
    login = client.post("/api/v1/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text
    return login.json()["access_token"]


def _copy_naive_bayes_workspace(dest: Path) -> None:
    (dest / "ml" / "models").mkdir(parents=True, exist_ok=True)
    (dest / "model_integration" / "manifests").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "ml" / "models" / "log_classifier.joblib", dest / "ml" / "models" / "log_classifier.joblib")
    shutil.copy2(PROJECT_ROOT / "ml" / "models" / "tfidf_vectorizer.joblib", dest / "ml" / "models" / "tfidf_vectorizer.joblib")
    shutil.copy2(
        PROJECT_ROOT / "model_integration" / "manifests" / "naive_bayes_manifest.json",
        dest / "model_integration" / "manifests" / "naive_bayes_manifest.json",
    )


# ==============================================================================
# 1. Registry Lifecycle, Versioning, Corruption & Concurrency Tests
# ==============================================================================

def test_discovery_metadata_load_unload_and_eval_metadata():
    reg = ModelRegistry()
    records = reg.list_lifecycle_records()
    ids = [r.model_id for r in records]
    assert ids == ["naive_bayes", "mlp", "lstm", "autoencoder"]

    nb = reg.get_lifecycle_record("naive_bayes")
    assert nb.framework == "scikit-learn"
    assert nb.active_version == "1.0.0"
    assert nb.available_versions == ["1.0.0"]
    assert nb.manifest_present is True
    assert nb.artifacts_ready is True
    assert nb.input_schema["input_dim"] == 59
    assert nb.evaluation_metadata is None

    loaded_rec = reg.load_model("naive_bayes", actor="test_runner")
    assert loaded_rec.loaded is True
    assert loaded_rec.lifecycle_status == ModelLifecycleStatus.LOADED.value

    eval_rec = reg.record_evaluation_metadata(
        model_id="naive_bayes",
        evaluation_run_id="eval-nb-1",
        dataset_ref="log_dataset.csv",
        metrics={"accuracy": 0.92},
        is_calibrated=True,
        status="completed",
    )
    assert eval_rec.evaluation_metadata is not None
    assert eval_rec.evaluation_metadata.evaluation_run_id == "eval-nb-1"

    unloaded_rec = reg.unload_model("naive_bayes", actor="test_runner")
    assert unloaded_rec.loaded is False
    assert unloaded_rec.lifecycle_status == ModelLifecycleStatus.READY.value


def test_missing_corrupted_and_failed_candidate_preserves_active_model(tmp_path: Path):
    # 1. Missing artifacts
    missing_reg = ModelRegistry(artifact_root=tmp_path / "empty_root")
    missing_nb = missing_reg.get_lifecycle_record("naive_bayes")
    assert missing_nb.artifacts_ready is False
    assert missing_nb.lifecycle_status == ModelLifecycleStatus.UNAVAILABLE.value

    # 2. Valid workspace -> load active model -> corrupt disk artifact -> reload fails safely
    iso_root = tmp_path / "iso_root"
    _copy_naive_bayes_workspace(iso_root)
    reg = ModelRegistry(artifact_root=iso_root)

    reg.load_model("naive_bayes", actor="admin")
    clf_before = reg.get_classifier("naive_bayes")
    pred_before = clf_before.predict("2026-10-16 08:00:01 [ERROR] Database connection timeout")
    assert pred_before.status == "SUCCESS"

    # Reject unknown version without touching active model
    with pytest.raises(ModelVersionError):
        reg.reload_model("naive_bayes", version="9.9.9", actor="admin")
    assert reg.get_lifecycle_record("naive_bayes").loaded is True

    # Corrupt joblib artifact on disk and attempt reload -> must fail AND preserve active model!
    (iso_root / "ml" / "models" / "log_classifier.joblib").write_bytes(b"corrupted_bytes")
    with pytest.raises(Exception):
        reg.reload_model("naive_bayes", version="1.0.0", actor="admin")

    clf_after = reg.get_classifier("naive_bayes")
    pred_after = clf_after.predict("2026-10-16 08:00:01 [ERROR] Database connection timeout")
    assert pred_after.status == "SUCCESS"
    assert pred_after.predicted_label == pred_before.predicted_label


def test_concurrent_inference_and_reload_safety():
    reg = ModelRegistry()
    reg.load_model("naive_bayes", actor="test")

    def _worker(idx: int) -> str:
        if idx % 5 == 0:
            reg.reload_model("naive_bayes", version="1.0.0", actor=f"worker_{idx}")
        clf = reg.get_classifier("naive_bayes")
        res = clf.predict("2026-10-16 08:00:01 [ERROR] Database connection timeout")
        return res.status

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(_worker, range(18)))
    assert all(s == "SUCCESS" for s in statuses)


# ==============================================================================
# 2. Lifecycle API Authentication, RBAC & Backward Compatibility Tests
# ==============================================================================

def test_lifecycle_apis_auth_rbac_and_phase12_2_compatibility(lifecycle_client: TestClient):
    # Unauthenticated rejected
    assert lifecycle_client.get("/api/v1/intelligence/models").status_code == 401

    dev_tok = _register_and_login(lifecycle_client, "lc_dev@autoops.local", role="developer")
    admin_tok = _register_and_login(lifecycle_client, "lc_admin@autoops.local", role="admin")
    dev_hdr = {"Authorization": f"Bearer {dev_tok}"}
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"}

    # Status reports 12.3
    status_resp = lifecycle_client.get("/api/v1/status")
    assert status_resp.status_code == 200
    assert "12.3" in status_resp.json()["completed_phases"]

    # Read endpoints accessible to authenticated developer
    models = lifecycle_client.get("/api/v1/intelligence/models", headers=dev_hdr)
    assert models.status_code == 200
    assert len(models.json()) == 4

    detail = lifecycle_client.get("/api/v1/intelligence/models/mlp", headers=dev_hdr)
    assert detail.status_code == 200
    assert detail.json()["active_version"] == "1.0.0"

    versions = lifecycle_client.get("/api/v1/intelligence/models/mlp/versions", headers=dev_hdr)
    assert versions.status_code == 200
    assert "1.0.0" in versions.json()["available_versions"]

    eval_resp = lifecycle_client.get("/api/v1/intelligence/models/mlp/evaluation", headers=dev_hdr)
    assert eval_resp.status_code == 200
    assert eval_resp.json()["status"] == "not_evaluated"

    # Unknown model -> 404
    assert lifecycle_client.get("/api/v1/intelligence/models/unknown_xyz", headers=dev_hdr).status_code == 404

    # Developer cannot reload or unload (403 Forbidden)
    assert lifecycle_client.post("/api/v1/intelligence/models/mlp/reload", headers=dev_hdr).status_code == 403
    assert lifecycle_client.post("/api/v1/intelligence/models/mlp/unload", headers=dev_hdr).status_code == 403

    # Admin can reload & unload
    rel = lifecycle_client.post(
        "/api/v1/intelligence/models/mlp/reload",
        json={"version": "1.0.0"},
        headers=admin_hdr,
    )
    assert rel.status_code == 200, rel.text
    assert rel.json()["loaded"] is True

    # Invalid version rejected (400)
    bad_ver = lifecycle_client.post(
        "/api/v1/intelligence/models/mlp/reload",
        json={"version": "9.9.9"},
        headers=admin_hdr,
    )
    assert bad_ver.status_code == 400

    # Phase 12.2 inference endpoint remains backward-compatible
    proj_id = lifecycle_client.post("/api/v1/projects", json={"name": "LC Proj"}, headers=dev_hdr).json()["id"]
    infer = lifecycle_client.post(
        f"/api/v1/projects/{proj_id}/intelligence/analyze-logs",
        json={"log_lines": ["2026-10-16 08:00:01 [ERROR] Database connection timeout"], "classifier_model": "mlp"},
        headers=dev_hdr,
    )
    assert infer.status_code == 200
    assert infer.json()["items"][0]["classification"]["predicted_label"] == "ERROR"
