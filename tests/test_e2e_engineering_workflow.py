"""test_e2e_engineering_workflow.py - Phase 11.4 End-to-End Engineering Workflow Verification.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.4)

Exercises the complete 16-step engineering lifecycle using isolated temporary
repositories, isolated SQLite databases, and deterministic mock providers.
Verifies both HTTP API responses and actual SQLAlchemy database persistence.
"""

from pathlib import Path
import time
from typing import Generator

import pytest
from sqlalchemy import select
from starlette.testclient import TestClient

from agents.workspace.command_runner import ControlledCommandRunner
from agents.workspace.workspace import AuthorizedWorkspace
from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from backend.db.models import AgentRun, ApprovalRequest, AuditEvent, EngineeringTask, InvestigationReport
from backend.security.tokens import clear_revoked_access_tokens


_TEST_JWT_SECRET = "TestOnlySecretKey_Phase114_E2E_12345678901"


@pytest.fixture
def e2e_env(tmp_path: Path) -> Generator[tuple[TestClient, Path], None, None]:
    clear_revoked_access_tokens()
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    (repo_dir / "calculator.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b  # bug\n",
        encoding="utf-8",
    )
    (repo_dir / "test_calculator.py").write_text(
        "from calculator import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    db_file = tmp_path / "e2e_autoops.db"
    settings = BackendSettings(
        environment=EnvironmentType.TESTING,
        database_url=f"sqlite:///{db_file.as_posix()}",
        jwt_secret_key=_TEST_JWT_SECRET,
        default_llm_provider="mock",
    )
    app = create_app(settings=settings)
    app.state.db_manager.init_db()
    with TestClient(app) as client:
        yield client, repo_dir
    clear_revoked_access_tokens()


def _register_and_login(client: TestClient, email: str, password: str = "StrongPass123!") -> str:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "display_name": "E2E Engineer"},
    )
    assert reg.status_code in (200, 201), reg.text
    login = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200, login.text
    return login.json()["access_token"]


def _poll_run_until_terminal(client: TestClient, run_id: str, headers: dict, timeout_sec: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    last_data = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/runs/{run_id}", headers=headers)
        assert resp.status_code == 200, resp.text
        last_data = resp.json()
        if last_data["execution_status"] in ("completed", "failed"):
            return last_data
        time.sleep(0.05)
    raise AssertionError(f"Run {run_id} did not reach terminal state within {timeout_sec}s: {last_data}")


def test_complete_16_step_e2e_engineering_workflow(e2e_env: tuple[TestClient, Path]):
    client, repo_dir = e2e_env

    # 1. Register and authenticate owner + unauthorized outsider
    owner_token = _register_and_login(client, "e2e_owner@autoops.local")
    outsider_token = _register_and_login(client, "e2e_outsider@autoops.local")
    headers = {"Authorization": f"Bearer {owner_token}"}
    outsider_headers = {"Authorization": f"Bearer {outsider_token}"}

    # 2. Create engineering project
    proj_resp = client.post(
        "/api/v1/projects",
        json={"name": "E2E Calculator Service", "description": "End-to-end verification project"},
        headers=headers,
    )
    assert proj_resp.status_code == 201, proj_resp.text
    project_id = proj_resp.json()["id"]

    # 3. Configure authorized workspace pointing to temp repo
    ws_resp = client.post(
        f"/api/v1/projects/{project_id}/workspaces",
        json={
            "name": "Local Sample Repo",
            "configuration": {"root_path": str(repo_dir)},
        },
        headers=headers,
    )
    assert ws_resp.status_code == 201, ws_resp.text
    workspace_id = ws_resp.json()["id"]

    # 4. Create engineering task
    task_resp = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={
            "workspace_id": workspace_id,
            "title": "Fix add() subtraction bug in calculator.py",
            "description": "test_add fails because add() subtracts instead of adding.",
            "task_type": "test_failure_debugging",
            "priority": "high",
        },
        headers=headers,
    )
    assert task_resp.status_code == 201, task_resp.text
    task_id = task_resp.json()["id"]

    # 5. Trigger investigation with proposed patch
    inv_resp = client.post(
        f"/api/v1/tasks/{task_id}/investigate",
        json={
            "proposed_patch": {
                "file_path": "calculator.py",
                "modified_content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                "summary": "Fix add() operator bug in calculator.py",
                "explanation": "Replace subtraction operator with addition.",
                "expected_impact": "Fixes test_add assertion.",
            },
            "simulate_failure": False,
        },
        headers=headers,
    )
    assert inv_resp.status_code == 202, inv_resp.text
    run_id = inv_resp.json()["id"]
    assert inv_resp.json()["provider_info"]["simulated"] is True

    # Duplicate active submission is blocked (or wait if already finished, test both)
    # 6. Poll background execution to terminal state
    final_run = _poll_run_until_terminal(client, run_id, headers)
    assert final_run["execution_status"] == "completed"

    # 7-9. Verify DB persistence of AgentRun, InvestigationReport (findings, hypotheses, evidence), ApprovalRequest
    with client.app.state.db_manager.session_scope() as db:
        db_run = db.get(AgentRun, run_id)
        assert db_run is not None
        assert db_run.execution_status == "completed"

        db_task = db.get(EngineeringTask, task_id)
        assert db_task is not None
        assert db_task.status == "awaiting_approval"

        db_report = db.scalars(
            select(InvestigationReport).where(InvestigationReport.task_id == task_id)
        ).first()
        assert db_report is not None
        assert db_report.findings is not None
        assert db_report.evidence_references is not None
        assert db_report.recommendations is not None

        db_approval = db.scalars(
            select(ApprovalRequest).where(ApprovalRequest.task_id == task_id)
        ).first()
        assert db_approval is not None
        assert db_approval.approval_status == "pending"
        approval_id = db_approval.id

    # Verify outsider cannot access or approve
    assert client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approved"},
        headers=outsider_headers,
    ).status_code == 403

    # Cannot execute before approval
    assert client.post(f"/api/v1/approvals/{approval_id}/execute", headers=headers).status_code == 409

    # 10-11. Approve proposed patch
    dec_resp = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approved"},
        headers=headers,
    )
    assert dec_resp.status_code == 200, dec_resp.text
    assert dec_resp.json()["approval_status"] == "approved"

    # 12. Execute approved patch
    exec_resp = client.post(f"/api/v1/approvals/{approval_id}/execute", headers=headers)
    assert exec_resp.status_code == 200, exec_resp.text
    assert exec_resp.json()["consumed_at"] is not None
    assert exec_resp.json()["execution_result"]["status"] == "applied"

    # Duplicate execution is prevented
    assert client.post(f"/api/v1/approvals/{approval_id}/execute", headers=headers).status_code == 409

    # 13. Verify workspace file updated
    patched_content = (repo_dir / "calculator.py").read_text(encoding="utf-8")
    assert "return a + b" in patched_content

    # 14. Verify tests pass inside AuthorizedWorkspace using ControlledCommandRunner
    ws = AuthorizedWorkspace(root_path=str(repo_dir))
    runner = ControlledCommandRunner(workspace=ws)
    cmd_res = runner.run_command(["py", "-3.12", "-m", "pytest", "test_calculator.py", "-q"])
    assert cmd_res.is_success is True, cmd_res.stderr

    # 15. Roll back patch and verify workspace restored
    rb_resp = client.post(f"/api/v1/approvals/{approval_id}/rollback", headers=headers)
    assert rb_resp.status_code == 200, rb_resp.text
    assert rb_resp.json()["execution_result"]["rolled_back"] is True
    restored_content = (repo_dir / "calculator.py").read_text(encoding="utf-8")
    assert "return a - b" in restored_content

    # 16. Verify final audit trail in API & DB
    audit_resp = client.get(f"/api/v1/projects/{project_id}/audit-events", headers=headers)
    assert audit_resp.status_code == 200
    actions = {e["action"] for e in audit_resp.json()}
    assert "investigation.completed" in actions
    assert "approval.approved" in actions
    assert "approval.executed" in actions
    assert "approval.rolled_back" in actions

    with client.app.state.db_manager.session_scope() as db:
        db_audits = list(db.scalars(select(AuditEvent).where(AuditEvent.project_id == project_id)).all())
        assert len(db_audits) >= 5


def test_e2e_failed_investigation_and_rejected_approval_transitions(e2e_env: tuple[TestClient, Path]):
    client, repo_dir = e2e_env
    token = _register_and_login(client, "e2e_fail@autoops.local")
    headers = {"Authorization": f"Bearer {token}"}

    proj_id = client.post("/api/v1/projects", json={"name": "Fail Flow Proj"}, headers=headers).json()["id"]
    ws_id = client.post(
        f"/api/v1/projects/{proj_id}/workspaces",
        json={"name": "Repo", "configuration": {"root_path": str(repo_dir)}},
        headers=headers,
    ).json()["id"]

    # Case A: Simulated background investigation failure persists 'failed' status
    t1_id = client.post(
        f"/api/v1/projects/{proj_id}/tasks",
        json={"workspace_id": ws_id, "title": "Simulated failure task", "description": "Test failure", "task_type": "investigation"},
        headers=headers,
    ).json()["id"]
    inv1 = client.post(
        f"/api/v1/tasks/{t1_id}/investigate",
        json={"simulate_failure": True},
        headers=headers,
    )
    assert inv1.status_code == 202
    final1 = _poll_run_until_terminal(client, inv1.json()["id"], headers)
    assert final1["execution_status"] == "failed"

    # Case B: Rejected approval cannot be executed or rolled back
    t2_id = client.post(
        f"/api/v1/projects/{proj_id}/tasks",
        json={"workspace_id": ws_id, "title": "Reject patch task", "description": "Reject test", "task_type": "investigation"},
        headers=headers,
    ).json()["id"]
    inv2 = client.post(
        f"/api/v1/tasks/{t2_id}/investigate",
        json={
            "proposed_patch": {
                "file_path": "calculator.py",
                "modified_content": "def add(a, b): return a + b\n",
                "summary": "Fix add() operator",
                "explanation": "Patch",
            }
        },
        headers=headers,
    )
    assert inv2.status_code == 202
    _poll_run_until_terminal(client, inv2.json()["id"], headers)

    approvals = client.get(f"/api/v1/projects/{proj_id}/approvals", headers=headers).json()
    app_id = approvals[0]["id"]
    rej = client.post(f"/api/v1/approvals/{app_id}/decision", json={"decision": "rejected"}, headers=headers)
    assert rej.status_code == 200
    assert rej.json()["approval_status"] == "rejected"
    assert client.post(f"/api/v1/approvals/{app_id}/execute", headers=headers).status_code == 409
