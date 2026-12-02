"""test_database_persistence.py - Verification Suite for Phase 9.2 Database Architecture & Persistence.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

import logging
from pathlib import Path
from typing import Generator

import pytest
from alembic import command
from alembic.config import Config
from fastapi import APIRouter, Depends
from sqlalchemy import inspect
from sqlalchemy.orm import Session
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType, get_settings, mask_database_url
from backend.db import (
    AgentRun,
    ApprovalRequest,
    AuditEvent,
    CrossProjectBoundaryError,
    DatabaseManager,
    DuplicateEntityError,
    EngineeringPersistenceService,
    EngineeringTask,
    EntityNotFoundError,
    IntegrityViolationError,
    InvestigationReport,
    PersistenceValidationError,
    Project,
    User,
    Workspace,
)
from backend.db.repositories import (
    AgentRunRepository,
    ApprovalRepository,
    AuditRepository,
    ProjectRepository,
    ReportRepository,
    TaskRepository,
    UserRepository,
    WorkspaceRepository,
)
from backend.dependencies import get_db
from backend.logging import SanitizingFormatter


@pytest.fixture
def temp_db_url(tmp_path: Path) -> str:
    """Provides an isolated temporary SQLite database URL per test."""
    db_file = tmp_path / "test_autoops.db"
    return f"sqlite:///{db_file.as_posix()}"


@pytest.fixture
def db_manager(temp_db_url: str) -> Generator[DatabaseManager, None, None]:
    """Creates an isolated DatabaseManager with schema initialized."""
    manager = DatabaseManager(database_url=temp_db_url)
    manager.init_db()
    try:
        yield manager
    finally:
        manager.dispose()


@pytest.fixture
def db_session(db_manager: DatabaseManager) -> Generator[Session, None, None]:
    """Provides a clean SQLAlchemy Session that rolls back/closes after each test."""
    session = db_manager.create_session()
    try:
        yield session
    finally:
        session.close()


# ============================================================================
# 1. Database Configuration & Secret Masking
# ============================================================================

def test_database_settings_env_override(monkeypatch, temp_db_url: str):
    """Verifies DATABASE_URL and DB pool settings load from environment variables."""
    monkeypatch.setenv("DATABASE_URL", temp_db_url)
    monkeypatch.setenv("AUTOOPS_DB_ECHO", "false")
    monkeypatch.setenv("AUTOOPS_DB_POOL_SIZE", "8")
    monkeypatch.setenv("AUTOOPS_DB_MAX_OVERFLOW", "12")

    get_settings.cache_clear()
    settings = get_settings()
    assert settings.database_url == temp_db_url
    assert settings.database_echo is False
    assert settings.database_pool_size == 8
    assert settings.database_max_overflow == 12
    get_settings.cache_clear()


def test_mask_database_url_and_log_redaction():
    """Ensures database credentials are masked in URLs and log output."""
    raw = "postgresql+psycopg2://autoops_user:SuperSecretPass99@db.internal:5432/autoops_prod"
    masked = mask_database_url(raw)
    assert "SuperSecretPass99" not in masked
    assert "autoops_user:***@" in masked
    assert "db.internal:5432/autoops_prod" in masked

    formatter = SanitizingFormatter("%(levelname)s: %(message)s")
    record = logging.LogRecord(
        name="db_test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=f"Connecting to {raw}",
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    assert "SuperSecretPass99" not in formatted
    assert "[REDACTED]" in formatted


# ============================================================================
# 2. Engine Initialization & SQLite Schema Creation
# ============================================================================

def test_sqlite_test_database_creation_and_connectivity(db_manager: DatabaseManager):
    """Verifies isolated SQLite schema creation and connectivity check."""
    assert db_manager.dialect_name == "sqlite"
    assert db_manager.check_connection() is True

    inspector = inspect(db_manager.engine)
    tables = set(inspector.get_table_names())
    expected_tables = {
        "users",
        "projects",
        "workspaces",
        "engineering_tasks",
        "agent_runs",
        "approval_requests",
        "audit_events",
        "investigation_reports",
    }
    assert expected_tables.issubset(tables)


# ============================================================================
# 3. Model Creation, Relationships & Foreign Keys
# ============================================================================

def test_model_creation_and_relationships(db_session: Session):
    """Verifies creation and relational navigation across all 8 ORM models."""
    user = User(email="Engineer@AutoOps.dev", display_name="Lead Engineer")
    db_session.add(user)
    db_session.flush()

    assert user.email == "engineer@autoops.dev"  # normalized lowercase
    assert user.created_at.tzinfo is not None

    project = Project(
        name="AutoOps Core",
        description="Core engineering platform",
        repository_url="https://github.com/example/autoops",
        owner_user_id=user.id,
    )
    db_session.add(project)
    db_session.flush()

    workspace = Workspace(
        project_id=project.id,
        name="main-workspace",
        description="Primary repo checkout",
        configuration={"branch": "main", "sandbox": True},
    )
    db_session.add(workspace)
    db_session.flush()

    task = EngineeringTask(
        project_id=project.id,
        workspace_id=workspace.id,
        title="Investigate memory leak in RAG indexer",
        description="Analyze heap growth during batch embedding.",
        task_type="performance_investigation",
        priority="high",
    )
    db_session.add(task)
    db_session.flush()

    run = AgentRun(
        task_id=task.id,
        project_id=project.id,
        agent_name="code_analysis_agent",
        execution_status="completed",
        provider_info={"provider": "gemini", "model": "gemini-2.5-flash"},
        input_summary="Profile rag/embeddings.py",
        output_summary="Identified unclosed tensor cache.",
        execution_metadata={"tokens_used": 1240},
    )
    db_session.add(run)
    db_session.flush()

    approval = ApprovalRequest(
        task_id=task.id,
        agent_run_id=run.id,
        requested_action="modify_file",
        proposed_changes_summary="Clear embedding cache after batch completion.",
    )
    db_session.add(approval)

    audit = AuditEvent(
        project_id=project.id,
        task_id=task.id,
        actor_reference=user.id,
        action="task.created",
        resource_type="engineering_task",
        resource_id=task.id,
        event_details={"priority": "high"},
    )
    db_session.add(audit)

    report = InvestigationReport(
        project_id=project.id,
        task_id=task.id,
        agent_run_id=run.id,
        report_type="performance_analysis",
        title="RAG Embedding Memory Report",
        summary="Batch embedding retains references across runs.",
        findings=[{"file": "rag/embeddings.py", "line": 88, "issue": "Unbounded list"}],
        evidence_references=["rag/embeddings.py#L88"],
        recommendations=["Use bounded batch generator"],
        confidence_score=0.92,
    )
    db_session.add(report)
    db_session.commit()

    # Verify relational navigation
    assert project.owner.id == user.id
    assert len(project.workspaces) == 1
    assert len(project.tasks) == 1
    assert len(task.agent_runs) == 1
    assert len(task.approval_requests) == 1
    assert len(task.investigation_reports) == 1
    assert report.agent_run.id == run.id


def test_foreign_key_constraint_enforced_in_sqlite(db_session: Session):
    """Verifies SQLite PRAGMA foreign_keys=ON rejects invalid foreign keys."""
    repo = ProjectRepository(db_session)
    with pytest.raises(IntegrityViolationError):
        repo.create(name="Orphan Project", owner_user_id="non-existent-user-id")
    db_session.rollback()


# ============================================================================
# 4. Repository CRUD & Service Layer
# ============================================================================

def test_repository_crud_operations(db_session: Session):
    """Verifies reusable CRUD operations across repositories."""
    user_repo = UserRepository(db_session)
    project_repo = ProjectRepository(db_session)
    workspace_repo = WorkspaceRepository(db_session)
    task_repo = TaskRepository(db_session)

    user = user_repo.create(email="dev@autoops.ai", display_name="Dev One")
    assert user_repo.get_by_email("dev@autoops.ai").id == user.id
    user_repo.update_profile(user.id, display_name="Dev Updated")
    assert user_repo.get_or_raise(user.id).display_name == "Dev Updated"

    # Duplicate email should raise DuplicateEntityError
    with pytest.raises(DuplicateEntityError):
        user_repo.create(email="dev@autoops.ai", display_name="Duplicate Dev")
    db_session.rollback()

    user = user_repo.create(email="dev2@autoops.ai", display_name="Dev Two")
    project = project_repo.create(name="Repo A", owner_user_id=user.id)
    ws = workspace_repo.create(project_id=project.id, name="ws-1", configuration={"mode": "safe"})
    workspace_repo.update_configuration(ws.id, {"mode": "safe", "readonly": True})
    assert workspace_repo.get_or_raise(ws.id).configuration["readonly"] is True

    task = task_repo.create(
        project_id=project.id,
        workspace_id=ws.id,
        title="Debug failing CI test",
        task_type="debugging",
    )
    task_repo.update_status(task.id, "in_progress")
    assert len(task_repo.list_by_project(project.id, status="in_progress")) == 1

    with pytest.raises(EntityNotFoundError):
        task_repo.get_or_raise("missing-task-id")


def test_service_layer_workflow_and_audit_trail(db_session: Session):
    """Verifies EngineeringPersistenceService end-to-end persistence and audit logging."""
    svc = EngineeringPersistenceService(db_session)

    owner = svc.create_user(email="architect@autoops.ai", display_name="Architect")
    project = svc.create_project(name="Payment Service", owner_user_id=owner.id)
    workspace = svc.create_workspace(project_id=project.id, name="default-ws")
    task = svc.create_task(
        project_id=project.id,
        workspace_id=workspace.id,
        title="Root-cause 502 gateway spike",
        task_type="rag_investigation",
        priority="critical",
        actor_reference=owner.id,
    )

    run = svc.start_agent_run(
        task_id=task.id,
        agent_name="log_analysis_agent",
        provider_info={"provider": "gemini", "model": "gemini-2.5-flash"},
        input_summary="Analyze gateway logs",
    )
    assert run.execution_status == "running"
    assert run.started_at is not None

    approval = svc.request_approval(
        task_id=task.id,
        agent_run_id=run.id,
        requested_action="update_timeout_config",
        proposed_changes_summary="Increase upstream timeout from 5s to 15s.",
        actor_reference="log_analysis_agent",
    )
    assert approval.approval_status == "pending"

    reviewed = svc.review_approval(
        approval_id=approval.id,
        decision="approved",
        reviewer_reference=owner.id,
    )
    assert reviewed.approval_status == "approved"
    assert reviewed.reviewed_at is not None

    completed_run = svc.complete_agent_run(
        run_id=run.id,
        output_summary="Timeout updated and verified.",
        execution_metadata={"duration_ms": 420},
    )
    assert completed_run.execution_status == "completed"
    assert completed_run.completed_at is not None

    report = svc.create_investigation_report(
        task_id=task.id,
        agent_run_id=run.id,
        report_type="root_cause_analysis",
        title="502 Gateway Spike RCA",
        summary="Upstream connection timeout was too aggressive.",
        findings=[{"component": "gateway", "cause": "5s timeout"}],
        evidence_references=["logs/gateway_2026.log#L410"],
        recommendations=["Set upstream timeout to 15s"],
        confidence_score=0.95,
        actor_reference="log_analysis_agent",
    )
    assert report.confidence_score == 0.95

    db_session.commit()

    # Verify audit history captured project, workspace, task, approval request, approval decision, and report
    audits = svc.get_project_audit_history(project.id)
    actions = {a.action for a in audits}
    assert {
        "project.created",
        "workspace.created",
        "task.created",
        "approval.requested",
        "approval.approved",
        "report.created",
    }.issubset(actions)


# ============================================================================
# 5. Validation & Cross-Project Boundary Integrity
# ============================================================================

def test_required_field_and_domain_validation(db_session: Session):
    """Verifies required fields, email format, confidence bounds, and secret prohibition."""
    with pytest.raises(PersistenceValidationError):
        User(email="not-an-email", display_name="Valid")

    with pytest.raises(PersistenceValidationError):
        User(email="valid@autoops.ai", display_name="   ")

    with pytest.raises(PersistenceValidationError):
        AgentRun(
            task_id="t1",
            project_id="p1",
            agent_name="debugger",
            provider_info={"api_key": "AIza-SECRET-DO-NOT-STORE"},
        )

    with pytest.raises(PersistenceValidationError):
        InvestigationReport(
            project_id="p1",
            task_id="t1",
            report_type="code_analysis",
            title="Report",
            summary="Summary",
            confidence_score=1.5,  # Out of [0.0, 1.0]
        )


def test_cross_project_boundary_protection(db_session: Session):
    """Ensures workspace, task, agent_run, approval, and report cannot cross project boundaries."""
    svc = EngineeringPersistenceService(db_session)
    owner = svc.create_user(email="boundary@autoops.ai", display_name="Boundary Tester")
    proj_a = svc.create_project(name="Project A", owner_user_id=owner.id)
    proj_b = svc.create_project(name="Project B", owner_user_id=owner.id)
    ws_b = svc.create_workspace(project_id=proj_b.id, name="ws-b")
    task_a = svc.create_task(project_id=proj_a.id, title="Task A", task_type="testing")
    task_b = svc.create_task(project_id=proj_b.id, title="Task B", task_type="testing")
    run_b = svc.start_agent_run(task_id=task_b.id, agent_name="testing_agent")
    db_session.commit()

    # 1. Task in Project A cannot reference Workspace in Project B
    with pytest.raises(CrossProjectBoundaryError):
        svc.create_task(
            project_id=proj_a.id,
            workspace_id=ws_b.id,
            title="Cross-project task",
            task_type="debugging",
        )
    db_session.rollback()

    # 2. Direct ORM AgentRun with mismatched project_id vs task.project_id
    bad_run = AgentRun(
        task_id=task_a.id,
        project_id=proj_b.id,
        agent_name="testing_agent",
    )
    db_session.add(bad_run)
    with pytest.raises(CrossProjectBoundaryError):
        db_session.flush()
    db_session.rollback()

    # 3. ApprovalRequest for Task A cannot reference AgentRun from Task B
    with pytest.raises(CrossProjectBoundaryError):
        svc.request_approval(
            task_id=task_a.id,
            agent_run_id=run_b.id,
            requested_action="delete_file",
            proposed_changes_summary="Cross-task approval attempt",
        )
    db_session.rollback()

    # 4. InvestigationReport for Task A cannot reference AgentRun from Task B
    with pytest.raises(CrossProjectBoundaryError):
        svc.create_investigation_report(
            task_id=task_a.id,
            agent_run_id=run_b.id,
            report_type="testing",
            title="Cross-project report",
            summary="Should fail",
        )
    db_session.rollback()


def test_audit_history_preserved_when_project_or_task_deleted(db_session: Session):
    """Verifies deleting a Project or Task does NOT cascade-delete AuditEvent history."""
    svc = EngineeringPersistenceService(db_session)
    owner = svc.create_user(email="auditkeep@autoops.ai", display_name="Auditor")
    project = svc.create_project(name="Ephemeral Project", owner_user_id=owner.id)
    task = svc.create_task(project_id=project.id, title="Temp Task", task_type="testing")
    db_session.commit()

    audit_ids = [a.id for a in svc.get_project_audit_history(project.id)]
    assert len(audit_ids) >= 2

    # Delete the project
    svc.projects.delete(project)
    db_session.commit()

    # Audit events must still exist with project_id/task_id set to NULL
    audit_repo = AuditRepository(db_session)
    for aid in audit_ids:
        preserved = audit_repo.get_by_id(aid)
        assert preserved is not None
        assert preserved.project_id is None


# ============================================================================
# 6. Alembic Migrations
# ============================================================================

def test_alembic_upgrade_and_downgrade_on_temp_sqlite(tmp_path: Path, monkeypatch):
    """Verifies Alembic migrations apply cleanly to an isolated temporary SQLite database."""
    migration_db = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{migration_db.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")

    manager = DatabaseManager(database_url=db_url)
    try:
        inspector = inspect(manager.engine)
        tables = set(inspector.get_table_names())
        assert "alembic_version" in tables
        assert "users" in tables
        assert "projects" in tables
        assert "investigation_reports" in tables
    finally:
        manager.dispose()

    command.downgrade(alembic_cfg, "base")

    manager_after = DatabaseManager(database_url=db_url)
    try:
        inspector_after = inspect(manager_after.engine)
        tables_after = set(inspector_after.get_table_names())
        assert "users" not in tables_after
        assert "projects" not in tables_after
    finally:
        manager_after.dispose()


# ============================================================================
# 7. FastAPI Integration, Session Cleanup & Existing Health Endpoints
# ============================================================================

def test_fastapi_get_db_dependency_and_health_endpoints(temp_db_url: str):
    """Verifies FastAPI get_db session lifecycle and Phase 9.1 health/status compatibility."""
    settings = BackendSettings(
        environment=EnvironmentType.TESTING,
        database_url=temp_db_url,
    )
    app = create_app(settings=settings)
    app.state.db_manager.init_db()

    probe_router = APIRouter()

    @probe_router.post("/_test/users")
    def create_probe_user(db: Session = Depends(get_db)):
        svc = EngineeringPersistenceService(db)
        user = svc.create_user(email="fastapi@autoops.ai", display_name="FastAPI User")
        db.commit()
        return {"id": user.id, "email": user.email}

    app.include_router(probe_router)

    try:
        client = TestClient(app, raise_server_exceptions=False)

        # Test DB dependency route
        res = client.post("/_test/users")
        assert res.status_code == 200
        assert res.json()["email"] == "fastapi@autoops.ai"

        # Existing Phase 9.1 health & status endpoints remain operational
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "healthy"

        v1_health = client.get("/api/v1/health")
        assert v1_health.status_code == 200
        assert v1_health.json()["status"] == "healthy"

        status_res = client.get("/api/v1/status")
        assert status_res.status_code == 200
        status_data = status_res.json()
        assert "9.2" in status_data["completed_phases"]
        assert "database" in status_data["subsystems"]
        assert status_data["subsystems"]["database"]["details"]["dialect"] == "sqlite"
        assert temp_db_url not in status_res.text
    finally:
        app.state.db_manager.dispose()
