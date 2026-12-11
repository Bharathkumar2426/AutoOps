"""test_autonomous_remediation.py - Phase 13.6 Autonomous Code Remediation & Self-Healing Tests.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.6)
"""

from pathlib import Path
import time
from typing import Generator, Tuple

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from backend.db.models import AuditEvent, ProjectMember, User
from backend.security.tokens import clear_revoked_access_tokens

_TEST_JWT_SECRET = "TestOnlySecretKey_Phase136_Remediation_123456"


@pytest.fixture
def rem_env(tmp_path: Path) -> Generator[Tuple[TestClient, Path], None, None]:
    clear_revoked_access_tokens()
    db_file = tmp_path / "rem_test.db"
    ws_dir = tmp_path / "sample_repo"
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "db_pool.py").write_text(
        "def connect_db(timeout=None):\n    return timeout\n",
        encoding="utf-8",
    )
    (ws_dir / ".env").write_text("SECRET_KEY=do_not_touch\n", encoding="utf-8")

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
        yield client, ws_dir
    clear_revoked_access_tokens()


def _register_and_login(client: TestClient, email: str) -> str:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPass123!", "display_name": "Rem User"},
    )
    assert reg.status_code in (200, 201), reg.text
    login = client.post("/api/v1/auth/login", json={"email": email, "password": "StrongPass123!"})
    assert login.status_code == 200, login.text
    return login.json()["access_token"]


def _create_investigated_report(client: TestClient, hdr: dict, ws_dir: Path) -> Tuple[str, str, str]:
    proj_id = client.post("/api/v1/projects", json={"name": "Rem Project"}, headers=hdr).json()["id"]
    ws_id = client.post(
        f"/api/v1/projects/{proj_id}/workspaces",
        json={
            "name": "Repo WS",
            "configuration": {"root_path": str(ws_dir)},
        },
        headers=hdr,
    ).json()["id"]
    task_id = client.post(
        f"/api/v1/projects/{proj_id}/tasks",
        json={
            "title": "Fix unbounded timeout in db_pool.py",
            "description": "db_pool.py uses timeout=None",
            "task_type": "debugging",
            "priority": "high",
            "workspace_id": ws_id,
        },
        headers=hdr,
    ).json()["id"]
    run_id = client.post(f"/api/v1/tasks/{task_id}/investigate", json={}, headers=hdr).json()["id"]
    for _ in range(100):
        r = client.get(f"/api/v1/runs/{run_id}", headers=hdr).json()
        if r["execution_status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    reports = client.get(f"/api/v1/tasks/{task_id}/reports", headers=hdr).json()
    return proj_id, task_id, reports[0]["id"]


def test_remediation_propose_validate_approve_apply_rollback_and_security(rem_env: Tuple[TestClient, Path]):
    client, ws_dir = rem_env
    assert "13.6" in client.get("/api/v1/status").json()["completed_phases"]

    owner_tok = _register_and_login(client, "rem_owner@autoops.local")
    viewer_tok = _register_and_login(client, "rem_viewer@autoops.local")
    outsider_tok = _register_and_login(client, "rem_outsider@autoops.local")
    hdr = {"Authorization": f"Bearer {owner_tok}"}
    viewer_hdr = {"Authorization": f"Bearer {viewer_tok}"}
    outsider_hdr = {"Authorization": f"Bearer {outsider_tok}"}

    proj_id, _, report_id = _create_investigated_report(client, hdr, ws_dir)

    with client.app.state.db_manager.session_scope() as db:
        vu = db.query(User).filter(User.email == "rem_viewer@autoops.local").one()
        db.add(ProjectMember(project_id=proj_id, user_id=vu.id, role="viewer"))

    # Path traversal & protected file (.env) rejected
    assert client.post(
        f"/api/v1/projects/{proj_id}/remediations/propose",
        json={"report_id": report_id, "target_file_path": "../secret.py"},
        headers=hdr,
    ).status_code == 400
    assert client.post(
        f"/api/v1/projects/{proj_id}/remediations/propose",
        json={"report_id": report_id, "target_file_path": ".env"},
        headers=hdr,
    ).status_code == 400

    # Syntax-invalid patch fails validation and cannot be approved
    bad_rem = client.post(
        f"/api/v1/projects/{proj_id}/remediations/propose",
        json={
            "report_id": report_id,
            "target_file_path": "db_pool.py",
            "proposed_content": "def broken(:\n    pass\n",
            "run_validation_tests": False,
        },
        headers=hdr,
    )
    assert bad_rem.status_code == 201
    assert bad_rem.json()["validation_status"] == "failed"
    assert client.post(
        f"/api/v1/projects/{proj_id}/remediations/{bad_rem.json()['id']}/decision",
        json={"decision": "approve"},
        headers=hdr,
    ).status_code == 400

    # Propose valid targeted fix -> pending_approval (never auto-applied!)
    prop = client.post(
        f"/api/v1/projects/{proj_id}/remediations/propose",
        json={"report_id": report_id, "target_file_path": "db_pool.py", "run_validation_tests": False},
        headers=hdr,
    )
    assert prop.status_code == 201, prop.text
    rem = prop.json()
    rem_id = rem["id"]
    assert rem["status"] == "pending_approval"
    assert "timeout=30" in rem["unified_diff"]
    assert "timeout=None" in (ws_dir / "db_pool.py").read_text(encoding="utf-8")

    # Viewer & outsider RBAC / IDOR checks
    assert client.post(
        f"/api/v1/projects/{proj_id}/remediations/{rem_id}/decision",
        json={"decision": "approve"},
        headers=viewer_hdr,
    ).status_code == 403
    assert client.get(f"/api/v1/projects/{proj_id}/remediations/{rem_id}", headers=outsider_hdr).status_code == 403

    # Cannot apply before approval (409)
    assert client.post(f"/api/v1/projects/{proj_id}/remediations/{rem_id}/apply", headers=hdr).status_code == 409

    # Approve & Apply
    dec = client.post(
        f"/api/v1/projects/{proj_id}/remediations/{rem_id}/decision",
        json={"decision": "approve", "reason": "Looks safe"},
        headers=hdr,
    )
    assert dec.status_code == 200
    assert dec.json()["status"] == "approved"

    applied = client.post(f"/api/v1/projects/{proj_id}/remediations/{rem_id}/apply", headers=hdr)
    assert applied.status_code == 200, applied.text
    assert applied.json()["status"] == "applied"
    assert "timeout=30" in (ws_dir / "db_pool.py").read_text(encoding="utf-8")

    # Rollback restores original file content
    rb = client.post(f"/api/v1/projects/{proj_id}/remediations/{rem_id}/rollback", headers=hdr)
    assert rb.status_code == 200, rb.text
    assert rb.json()["status"] == "rolled_back"
    assert "timeout=None" in (ws_dir / "db_pool.py").read_text(encoding="utf-8")

    # Audit events recorded
    with client.app.state.db_manager.session_scope() as db:
        actions = {e.action for e in db.query(AuditEvent).filter(AuditEvent.project_id == proj_id).all()}
        assert {"remediation.proposed", "remediation.approved", "remediation.applied", "remediation.rolled_back"}.issubset(actions)


def test_stale_file_conflict_and_rejection_lifecycle(rem_env: Tuple[TestClient, Path]):
    client, ws_dir = rem_env
    owner_tok = _register_and_login(client, "stale_owner@autoops.local")
    hdr = {"Authorization": f"Bearer {owner_tok}"}
    proj_id, _, report_id = _create_investigated_report(client, hdr, ws_dir)

    rem = client.post(
        f"/api/v1/projects/{proj_id}/remediations/propose",
        json={"report_id": report_id, "target_file_path": "db_pool.py", "run_validation_tests": False},
        headers=hdr,
    ).json()
    rem_id = rem["id"]
    assert client.post(
        f"/api/v1/projects/{proj_id}/remediations/{rem_id}/decision",
        json={"decision": "approve"},
        headers=hdr,
    ).status_code == 200

    # Simulate external user modification before apply -> must fail with 409 Conflict
    (ws_dir / "db_pool.py").write_text("def connect_db(timeout=60):\n    return timeout\n", encoding="utf-8")
    conflict = client.post(f"/api/v1/projects/{proj_id}/remediations/{rem_id}/apply", headers=hdr)
    assert conflict.status_code == 409
    assert "stale patch conflict" in conflict.text.lower()
    assert "timeout=60" in (ws_dir / "db_pool.py").read_text(encoding="utf-8")

    # Reject flow
    rem2 = client.post(
        f"/api/v1/projects/{proj_id}/remediations/propose",
        json={"report_id": report_id, "target_file_path": "db_pool.py", "run_validation_tests": False},
        headers=hdr,
    ).json()
    rej = client.post(
        f"/api/v1/projects/{proj_id}/remediations/{rem2['id']}/decision",
        json={"decision": "reject", "reason": "Not needed"},
        headers=hdr,
    )
    assert rej.status_code == 200
    assert rej.json()["status"] == "rejected"
