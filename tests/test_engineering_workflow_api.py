"""test_engineering_workflow_api.py - Verification Suite for Phase 9.4 Engineering Workflow API Integration.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.4)
"""

from pathlib import Path
from typing import Generator

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from backend.db import AuditEvent, DatabaseManager


_TEST_JWT_SECRET = "TestOnlySecretKey_Phase94_1234567890123456"


@pytest.fixture
def workflow_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Provides a TestClient with isolated SQLite DB and clean executor shutdown."""
    db_file = tmp_path / "workflow_test.db"
    settings = BackendSettings(
        environment=EnvironmentType.TESTING,
        database_url=f"sqlite:///{db_file.as_posix()}",
        jwt_secret_key=_TEST_JWT_SECRET,
        default_llm_provider="mock",
    )
    app = create_app(settings=settings)
    app.state.db_manager.init_db()
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.state.investigation_executor.shutdown(wait=True)
        app.state.db_manager.dispose()


def _register_and_login(client: TestClient, email: str, name: str) -> dict:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "display_name": name, "password": "StrongPass!2026"},
    )
    assert reg.status_code == 201, reg.text
    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "StrongPass!2026"},
    )
    assert login.status_code == 200, login.text
    return login.json()


# ============================================================================
# 1. Project, Workspace & Task Management APIs
# ============================================================================

def test_project_workspace_and_task_lifecycle(workflow_client: TestClient, tmp_path: Path):
    """Verifies project CRUD, workspace creation, and task filtering/pagination."""
    owner = _register_and_login(workflow_client, "owner94@autoops.dev", "Owner")
    headers = {"Authorization": f"Bearer {owner['access_token']}"}

    # Create project
    p_res = workflow_client.post(
        "/api/v1/projects",
        json={"name": "Telemetry Engine", "description": "Distributed tracing backend"},
        headers=headers,
    )
    assert p_res.status_code == 201
    project_id = p_res.json()["id"]

    # List & get & update project
    assert len(workflow_client.get("/api/v1/projects", headers=headers).json()) == 1
    assert workflow_client.get(f"/api/v1/projects/{project_id}", headers=headers).status_code == 200
    upd = workflow_client.patch(
        f"/api/v1/projects/{project_id}",
        json={"description": "Updated description", "status": "active"},
        headers=headers,
    )
    assert upd.status_code == 200
    assert upd.json()["description"] == "Updated description"

    # Create workspace
    ws_dir = tmp_path / "repo_ws"
    ws_dir.mkdir()
    ws_res = workflow_client.post(
        f"/api/v1/projects/{project_id}/workspaces",
        json={"name": "main-checkout", "configuration": {"root_path": str(ws_dir)}},
        headers=headers,
    )
    assert ws_res.status_code == 201
    ws_id = ws_res.json()["id"]
    assert workflow_client.get(f"/api/v1/workspaces/{ws_id}", headers=headers).status_code == 200
    assert len(workflow_client.get(f"/api/v1/projects/{project_id}/workspaces", headers=headers).json()) == 1

    # Create multiple task types
    for title, ttype, prio in [
        ("Memory leak in worker", "performance_investigation", "high"),
        ("Parse 502 error logs", "log_analysis", "medium"),
        ("Analyze auth module", "code_analysis", "low"),
    ]:
        t_res = workflow_client.post(
            f"/api/v1/projects/{project_id}/tasks",
            json={"title": title, "task_type": ttype, "workspace_id": ws_id, "priority": prio},
            headers=headers,
        )
        assert t_res.status_code == 201

    # Filter & paginate tasks
    filtered = workflow_client.get(
        f"/api/v1/projects/{project_id}/tasks?task_type=log_analysis",
        headers=headers,
    )
    assert filtered.status_code == 200
    assert len(filtered.json()) == 1
    assert filtered.json()[0]["title"] == "Parse 502 error logs"

    paged = workflow_client.get(
        f"/api/v1/projects/{project_id}/tasks?limit=2&offset=0",
        headers=headers,
    )
    assert len(paged.json()) == 2


# ============================================================================
# 2. Background Investigation, RAG Evidence & Multi-Agent Orchestration
# ============================================================================

def test_investigation_submission_rag_evidence_and_report_persistence(
    workflow_client: TestClient,
    tmp_path: Path,
):
    """Verifies end-to-end investigation with real workspace RAG indexing & multi-agent orchestration."""
    owner = _register_and_login(workflow_client, "investigator@autoops.dev", "Investigator")
    headers = {"Authorization": f"Bearer {owner['access_token']}"}

    # Create real temporary workspace with source & log files
    ws_dir = tmp_path / "sample_service"
    ws_dir.mkdir()
    (ws_dir / "gateway.py").write_text(
        "def connect_upstream(timeout=5):\n"
        "    # Connection timeout error when upstream exceeds 5s\n"
        "    raise TimeoutError('Upstream connection timeout after 5s')\n",
        encoding="utf-8",
    )
    (ws_dir / "error.log").write_text(
        "2026-12-01 ERROR gateway: Upstream connection timeout after 5s on /api/orders\n",
        encoding="utf-8",
    )

    project = workflow_client.post(
        "/api/v1/projects",
        json={"name": "Order Gateway"},
        headers=headers,
    ).json()
    ws = workflow_client.post(
        f"/api/v1/projects/{project['id']}/workspaces",
        json={"name": "local-repo", "configuration": {"root_path": str(ws_dir)}},
        headers=headers,
    ).json()
    task = workflow_client.post(
        f"/api/v1/projects/{project['id']}/tasks",
        json={
            "title": "Upstream connection timeout on /api/orders",
            "description": "Investigate TimeoutError in gateway.py and error.log",
            "task_type": "root_cause_analysis",
            "workspace_id": ws["id"],
            "priority": "high",
        },
        headers=headers,
    ).json()

    # Submit investigation -> 202 Accepted with run_id
    inv_res = workflow_client.post(
        f"/api/v1/tasks/{task['id']}/investigate",
        json={},
        headers=headers,
    )
    assert inv_res.status_code == 202
    run = inv_res.json()
    assert run["execution_status"] in ("queued", "running", "completed")

    # Wait for background executor to finish
    workflow_client.app.state.investigation_executor.wait_for_run(run["id"], timeout=20.0)

    # Poll run status
    run_status = workflow_client.get(f"/api/v1/runs/{run['id']}", headers=headers)
    assert run_status.status_code == 200
    run_data = run_status.json()
    assert run_data["execution_status"] == "completed"
    assert run_data["started_at"] is not None
    assert run_data["completed_at"] is not None
    assert run_data["provider_info"]["simulated"] is True

    # Retrieve persisted reports
    reports_res = workflow_client.get(f"/api/v1/tasks/{task['id']}/reports", headers=headers)
    assert reports_res.status_code == 200
    reports = reports_res.json()
    assert len(reports) == 1
    report = reports[0]
    assert len(report["evidence_references"]) >= 1
    assert len(report["findings"]) >= 1
    assert len(report["recommendations"]) >= 1
    assert "root_cause_hypotheses" in report["report_metadata"]
    assert "provider_info" in report["report_metadata"]
    assert report["confidence_score"] > 0.5

    # Single report retrieval
    single_rep = workflow_client.get(f"/api/v1/reports/{report['id']}", headers=headers)
    assert single_rep.status_code == 200


def test_investigation_without_workspace_records_missing_evidence_honestly(workflow_client: TestClient):
    """Ensures investigations without workspace data explicitly record limitations instead of fabricating evidence."""
    owner = _register_and_login(workflow_client, "honest@autoops.dev", "Honest")
    headers = {"Authorization": f"Bearer {owner['access_token']}"}

    project = workflow_client.post("/api/v1/projects", json={"name": "No-WS Project"}, headers=headers).json()
    task = workflow_client.post(
        f"/api/v1/projects/{project['id']}/tasks",
        json={"title": "Investigate unknown crash", "task_type": "bug_investigation"},
        headers=headers,
    ).json()

    run = workflow_client.post(f"/api/v1/tasks/{task['id']}/investigate", headers=headers).json()
    workflow_client.app.state.investigation_executor.wait_for_run(run["id"], timeout=20.0)

    reports = workflow_client.get(f"/api/v1/tasks/{task['id']}/reports", headers=headers).json()
    assert len(reports) == 1
    assert reports[0]["evidence_references"] == []
    assert len(reports[0]["report_metadata"]["limitations"]) >= 1
    assert reports[0]["confidence_score"] < 0.6


def test_failed_investigation_persists_failure_state(workflow_client: TestClient):
    """Verifies exceptions in background worker persist 'failed' status and error_info."""
    owner = _register_and_login(workflow_client, "failtest@autoops.dev", "FailTester")
    headers = {"Authorization": f"Bearer {owner['access_token']}"}

    project = workflow_client.post("/api/v1/projects", json={"name": "Fail Project"}, headers=headers).json()
    task = workflow_client.post(
        f"/api/v1/projects/{project['id']}/tasks",
        json={"title": "Simulate crash", "task_type": "debugging"},
        headers=headers,
    ).json()

    run = workflow_client.post(
        f"/api/v1/tasks/{task['id']}/investigate",
        json={"simulate_failure": True},
        headers=headers,
    ).json()
    workflow_client.app.state.investigation_executor.wait_for_run(run["id"], timeout=20.0)

    run_data = workflow_client.get(f"/api/v1/runs/{run['id']}", headers=headers).json()
    assert run_data["execution_status"] == "failed"
    assert "Simulated investigation execution failure" in run_data["error_info"]


def test_duplicate_active_investigation_is_rejected(workflow_client: TestClient):
    """Verifies duplicate submission prevention when an active run already exists."""
    owner = _register_and_login(workflow_client, "dup@autoops.dev", "Dup")
    headers = {"Authorization": f"Bearer {owner['access_token']}"}

    project = workflow_client.post("/api/v1/projects", json={"name": "Dup Project"}, headers=headers).json()
    task = workflow_client.post(
        f"/api/v1/projects/{project['id']}/tasks",
        json={"title": "Task", "task_type": "code_analysis"},
        headers=headers,
    ).json()

    # Insert an active 'running' run directly to deterministically test 409 conflict
    db_mgr: DatabaseManager = workflow_client.app.state.db_manager
    with db_mgr.session_scope() as session:
        from backend.db.repositories import AgentRunRepository

        AgentRunRepository(session).create(
            task_id=task["id"],
            project_id=project["id"],
            agent_name="coordinator_orchestrator",
            execution_status="running",
        )

    dup_res = workflow_client.post(f"/api/v1/tasks/{task['id']}/investigate", headers=headers)
    assert dup_res.status_code == 409


# ============================================================================
# 3. Human Approval, Safe Patch Execution, Rollback & Safety Boundaries
# ============================================================================

def test_approval_execution_rollback_and_safety_boundaries(
    workflow_client: TestClient,
    tmp_path: Path,
):
    """Verifies approval gating, SafePatcher execution, rollback, reuse block, and path traversal block."""
    owner = _register_and_login(workflow_client, "appowner@autoops.dev", "Owner")
    viewer = _register_and_login(workflow_client, "appviewer@autoops.dev", "Viewer")
    owner_headers = {"Authorization": f"Bearer {owner['access_token']}"}
    viewer_headers = {"Authorization": f"Bearer {viewer['access_token']}"}

    ws_dir = tmp_path / "patch_ws"
    ws_dir.mkdir()
    target_file = ws_dir / "config.py"
    target_file.write_text("TIMEOUT = 5\n", encoding="utf-8")

    project = workflow_client.post("/api/v1/projects", json={"name": "Patchable"}, headers=owner_headers).json()
    workflow_client.post(
        f"/api/v1/projects/{project['id']}/members",
        json={"user_id": viewer["user"]["id"], "role": "viewer"},
        headers=owner_headers,
    )
    ws = workflow_client.post(
        f"/api/v1/projects/{project['id']}/workspaces",
        json={"name": "ws", "configuration": {"root_path": str(ws_dir)}},
        headers=owner_headers,
    ).json()
    task = workflow_client.post(
        f"/api/v1/projects/{project['id']}/tasks",
        json={"title": "Increase timeout", "task_type": "bug_investigation", "workspace_id": ws["id"]},
        headers=owner_headers,
    ).json()

    run = workflow_client.post(
        f"/api/v1/tasks/{task['id']}/investigate",
        json={
            "proposed_patch": {
                "requested_action": "patch_apply",
                "file_path": "config.py",
                "modified_content": "TIMEOUT = 15\n",
                "summary": "Increase upstream timeout from 5s to 15s.",
            }
        },
        headers=owner_headers,
    ).json()
    workflow_client.app.state.investigation_executor.wait_for_run(run["id"], timeout=20.0)

    approvals = workflow_client.get(
        f"/api/v1/projects/{project['id']}/approvals?status=pending",
        headers=owner_headers,
    ).json()
    assert len(approvals) == 1
    approval_id = approvals[0]["id"]

    # File MUST NOT be modified before approval
    assert target_file.read_text(encoding="utf-8") == "TIMEOUT = 5\n"

    # Viewer cannot approve or execute (403)
    assert (
        workflow_client.post(
            f"/api/v1/approvals/{approval_id}/decision",
            json={"decision": "approved"},
            headers=viewer_headers,
        ).status_code
        == 403
    )

    # Cannot execute before approval (409)
    assert workflow_client.post(f"/api/v1/approvals/{approval_id}/execute", headers=owner_headers).status_code == 409

    # Owner approves
    dec = workflow_client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approved"},
        headers=owner_headers,
    )
    assert dec.status_code == 200
    assert dec.json()["approval_status"] == "approved"

    # Owner executes approved patch
    exe = workflow_client.post(f"/api/v1/approvals/{approval_id}/execute", headers=owner_headers)
    assert exe.status_code == 200
    assert exe.json()["consumed_at"] is not None
    assert exe.json()["execution_result"]["status"] == "applied"
    assert target_file.read_text(encoding="utf-8") == "TIMEOUT = 15\n"

    # Consumed approval cannot be reused (409)
    assert workflow_client.post(f"/api/v1/approvals/{approval_id}/execute", headers=owner_headers).status_code == 409

    # Rollback restores original file content
    rb = workflow_client.post(f"/api/v1/approvals/{approval_id}/rollback", headers=owner_headers)
    assert rb.status_code == 200
    assert rb.json()["execution_result"]["rolled_back"] is True
    assert target_file.read_text(encoding="utf-8") == "TIMEOUT = 5\n"

    # Cannot rollback twice (409)
    assert workflow_client.post(f"/api/v1/approvals/{approval_id}/rollback", headers=owner_headers).status_code == 409

    # Path traversal attempt in approval payload is blocked (403)
    traversal_task = workflow_client.post(
        f"/api/v1/projects/{project['id']}/tasks",
        json={"title": "Traversal test", "task_type": "debugging", "workspace_id": ws["id"]},
        headers=owner_headers,
    ).json()
    trav_run = workflow_client.post(
        f"/api/v1/tasks/{traversal_task['id']}/investigate",
        json={
            "proposed_patch": {
                "requested_action": "patch_apply",
                "file_path": "../../outside.txt",
                "modified_content": "pwned",
                "summary": "Attempt path traversal",
            }
        },
        headers=owner_headers,
    ).json()
    workflow_client.app.state.investigation_executor.wait_for_run(trav_run["id"], timeout=20.0)
    trav_app = workflow_client.get(
        f"/api/v1/projects/{project['id']}/approvals?status=pending",
        headers=owner_headers,
    ).json()[0]
    workflow_client.post(
        f"/api/v1/approvals/{trav_app['id']}/decision",
        json={"decision": "approved"},
        headers=owner_headers,
    )
    trav_exe = workflow_client.post(f"/api/v1/approvals/{trav_app['id']}/execute", headers=owner_headers)
    assert trav_exe.status_code == 403


# ============================================================================
# 4. Authorization, Cross-Project IDOR, Audit & Health Regression
# ============================================================================

def test_cross_project_idor_audit_and_status(workflow_client: TestClient):
    """Verifies unauthenticated/cross-project blocking, audit trail, and /api/v1/status."""
    user_a = _register_and_login(workflow_client, "usera@autoops.dev", "User A")
    user_b = _register_and_login(workflow_client, "userb@autoops.dev", "User B")
    headers_a = {"Authorization": f"Bearer {user_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {user_b['access_token']}"}

    # Unauthenticated requests fail with 401
    assert workflow_client.get("/api/v1/projects").status_code == 401

    proj_a = workflow_client.post("/api/v1/projects", json={"name": "Secret A"}, headers=headers_a).json()
    task_a = workflow_client.post(
        f"/api/v1/projects/{proj_a['id']}/tasks",
        json={"title": "Private Task", "task_type": "code_analysis"},
        headers=headers_a,
    ).json()

    # User B cannot access User A's project or task (403)
    assert workflow_client.get(f"/api/v1/projects/{proj_a['id']}", headers=headers_b).status_code == 403
    assert workflow_client.get(f"/api/v1/tasks/{task_a['id']}", headers=headers_b).status_code == 403
    assert workflow_client.post(f"/api/v1/tasks/{task_a['id']}/investigate", headers=headers_b).status_code == 403
    assert workflow_client.get(f"/api/v1/projects/{proj_a['id']}/reports", headers=headers_b).status_code == 403
    assert workflow_client.get(f"/api/v1/projects/{proj_a['id']}/approvals", headers=headers_b).status_code == 403
    assert workflow_client.get(f"/api/v1/projects/{proj_a['id']}/audit-events", headers=headers_b).status_code == 403

    # Audit events API returns persisted project audit events for authorized user
    audit_res = workflow_client.get(f"/api/v1/projects/{proj_a['id']}/audit-events", headers=headers_a)
    assert audit_res.status_code == 200
    api_actions = {e["action"] for e in audit_res.json()}
    assert "project.created" in api_actions
    assert "task.created" in api_actions

    # Audit events recorded
    db_mgr: DatabaseManager = workflow_client.app.state.db_manager
    with db_mgr.session_scope() as session:
        events = session.query(AuditEvent).filter_by(project_id=proj_a["id"]).all()
        actions = {e.action for e in events}
        assert "project.created" in actions
        assert "task.created" in actions

    # Existing health & status endpoints
    assert workflow_client.get("/health").status_code == 200
    assert workflow_client.get("/api/v1/health").status_code == 200
    status_data = workflow_client.get("/api/v1/status").json()
    assert "9.4" in status_data["completed_phases"]
    assert "workflows" in status_data["subsystems"]
