"""test_auth_and_authorization.py - Verification Suite for Phase 9.3 Authentication & Authorization.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""

from datetime import timedelta
import logging
from pathlib import Path
from typing import Generator

from alembic import command
from alembic.config import Config
from jose import jwt
import pytest
from sqlalchemy import text
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from backend.db import (
    DatabaseManager,
    EngineeringPersistenceService,
    RefreshToken,
    User,
)
from backend.db.services.auth_service import AuthorizationService
from backend.logging import SanitizingFormatter
from backend.security import (
    AuthorizationError,
    PasswordPolicyError,
    Permission,
    PlatformRole,
    TokenValidationError,
    create_access_token,
    decode_access_token,
    hash_password,
    hash_refresh_token,
    verify_password,
)


_TEST_JWT_SECRET = "TestOnlySecretKey_NotForProduction_1234567890"


@pytest.fixture
def auth_settings(tmp_path: Path) -> BackendSettings:
    """Provides isolated test settings with a temporary SQLite DB and test JWT secret."""
    db_file = tmp_path / "auth_test.db"
    return BackendSettings(
        environment=EnvironmentType.TESTING,
        database_url=f"sqlite:///{db_file.as_posix()}",
        jwt_secret_key=_TEST_JWT_SECRET,
        jwt_algorithm="HS256",
        jwt_access_token_expire_minutes=15,
        jwt_refresh_token_expire_days=7,
    )


@pytest.fixture
def auth_client(auth_settings: BackendSettings) -> Generator[TestClient, None, None]:
    """Provides a TestClient backed by an initialized isolated SQLite database."""
    app = create_app(settings=auth_settings)
    app.state.db_manager.init_db()
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.state.db_manager.dispose()


def _register_and_login(
    client: TestClient,
    email: str,
    display_name: str,
    password: str = "StrongPass!2026",
) -> dict:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "display_name": display_name, "password": password},
    )
    assert reg.status_code == 201, reg.text
    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200, login.text
    return login.json()


# ============================================================================
# 1. Password Hashing & Strength Policy
# ============================================================================

def test_argon2id_password_hashing_and_verification():
    """Verifies Argon2id hashing format and constant-time verification."""
    pw = "ValidPassword!2026"
    hashed = hash_password(pw)
    assert hashed.startswith("$argon2id$")
    assert verify_password(pw, hashed) is True
    assert verify_password("WrongPassword!2026", hashed) is False
    assert verify_password(pw, None) is False


@pytest.mark.parametrize(
    "weak_pw",
    [
        "short",
        "alllowercase123!",
        "ALLUPPERCASE123!",
        "NoDigitsHere!@#",
        "NoSpecialChars123",
        "          ",
    ],
)
def test_password_strength_validation_rejects_weak_passwords(weak_pw: str):
    """Verifies weak passwords are rejected by password policy."""
    with pytest.raises(PasswordPolicyError):
        hash_password(weak_pw)


# ============================================================================
# 2. Registration, Duplicate Rejection & Mass-Assignment Protection
# ============================================================================

def test_user_registration_and_duplicate_rejection(auth_client: TestClient):
    """Verifies registration, email normalization, safe schema, and duplicate rejection."""
    res = auth_client.post(
        "/api/v1/auth/register",
        json={
            "email": "Alice.Engineer@AutoOps.dev",
            "display_name": "Alice Engineer",
            "password": "StrongPass!2026",
        },
    )
    assert res.status_code == 201
    data = res.json()
    assert data["email"] == "alice.engineer@autoops.dev"
    assert data["display_name"] == "Alice Engineer"
    assert data["role"] == "developer"
    assert data["is_active"] is True
    assert "password_hash" not in data
    assert "password" not in data

    # Case-insensitive duplicate email rejected with 409
    dup = auth_client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice.engineer@autoops.dev",
            "display_name": "Alice Clone",
            "password": "StrongPass!2026",
        },
    )
    assert dup.status_code == 409


def test_registration_prevents_role_mass_assignment(auth_client: TestClient):
    """Prevents privilege escalation via extra fields like role='admin' on registration."""
    res = auth_client.post(
        "/api/v1/auth/register",
        json={
            "email": "attacker@autoops.dev",
            "display_name": "Attacker",
            "password": "StrongPass!2026",
            "role": "admin",
        },
    )
    assert res.status_code == 422


# ============================================================================
# 3. Login, Generic Errors & JWT Validation
# ============================================================================

def test_login_and_invalid_credentials_generic_errors(auth_client: TestClient):
    """Verifies login success and identical generic 401 errors for bad email/password."""
    _register_and_login(auth_client, "bob@autoops.dev", "Bob")

    bad_pw = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "bob@autoops.dev", "password": "WrongPassword!99"},
    )
    bad_email = auth_client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@autoops.dev", "password": "WrongPassword!99"},
    )
    assert bad_pw.status_code == 401
    assert bad_email.status_code == 401
    # Generic identical message prevents user enumeration
    assert bad_pw.json()["error"]["message"] == bad_email.json()["error"]["message"]


def test_jwt_validation_rejects_expired_tampered_and_unsigned_tokens(auth_settings: BackendSettings):
    """Verifies JWT signature, expiry, issuer, and algorithm enforcement."""
    valid_token = create_access_token("user-123", "developer", auth_settings)
    claims = decode_access_token(valid_token, auth_settings)
    assert claims["sub"] == "user-123"
    assert claims["role"] == "developer"
    assert claims["type"] == "access"

    # Expired token
    expired_token = create_access_token(
        "user-123",
        "developer",
        auth_settings,
        expires_delta=timedelta(seconds=-5),
    )
    with pytest.raises(TokenValidationError):
        decode_access_token(expired_token, auth_settings)

    # Tampered signature
    parts = valid_token.split(".")
    tampered = f"{parts[0]}.{parts[1]}.tamperedSignatureValue"
    with pytest.raises(TokenValidationError):
        decode_access_token(tampered, auth_settings)

    # Unsigned alg=none token
    unsigned_token = jwt.encode(
        {"sub": "user-123", "role": "admin", "type": "access", "iss": "autoops-ai", "exp": 9999999999},
        "",
        algorithm="HS256",
    )
    # Replace header with alg=none
    import base64
    import json

    none_header = base64.urlsafe_b64encode(json.dumps({"alg": "none", "typ": "JWT"}).encode()).rstrip(b"=").decode()
    none_token = f"{none_header}.{unsigned_token.split('.')[1]}."
    with pytest.raises(TokenValidationError):
        decode_access_token(none_token, auth_settings)


def test_production_requires_explicit_jwt_secret():
    """Ensures production environment refuses to operate without a strong JWT secret."""
    prod_settings = BackendSettings(environment=EnvironmentType.PRODUCTION, jwt_secret_key=None)
    with pytest.raises(RuntimeError):
        prod_settings.get_effective_jwt_secret()


# ============================================================================
# 4. Refresh Token Rotation, Reuse Detection & Logout Revocation
# ============================================================================

def test_refresh_token_rotation_and_reuse_detection(auth_client: TestClient):
    """Verifies refresh rotation, hashed DB storage, and family revocation on replay."""
    tokens = _register_and_login(auth_client, "rotator@autoops.dev", "Rotator")
    refresh_1 = tokens["refresh_token"]

    # Verify raw refresh token is NOT stored in DB (only SHA-256 hash)
    db_manager: DatabaseManager = auth_client.app.state.db_manager
    with db_manager.session_scope() as session:
        stored = session.query(RefreshToken).filter_by(token_hash=hash_refresh_token(refresh_1)).first()
        assert stored is not None
        assert stored.token_hash != refresh_1

    # Rotate refresh_1 -> refresh_2
    rot_res = auth_client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_1})
    assert rot_res.status_code == 200
    refresh_2 = rot_res.json()["refresh_token"]
    assert refresh_2 != refresh_1

    # Replay refresh_1 -> MUST fail AND revoke refresh_2's family!
    replay_res = auth_client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_1})
    assert replay_res.status_code == 401

    # Now refresh_2 must ALSO be revoked due to family revocation
    after_reuse_res = auth_client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_2})
    assert after_reuse_res.status_code == 401


def test_logout_revokes_refresh_token_and_me_endpoint(auth_client: TestClient):
    """Verifies /auth/me and /auth/logout refresh-token revocation."""
    # Unauthenticated /me fails
    assert auth_client.get("/api/v1/auth/me").status_code == 401

    tokens = _register_and_login(auth_client, "me@autoops.dev", "Me User")
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}

    me_res = auth_client.get("/api/v1/auth/me", headers=headers)
    assert me_res.status_code == 200
    assert me_res.json()["email"] == "me@autoops.dev"

    logout_res = auth_client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": tokens["refresh_token"]},
        headers=headers,
    )
    assert logout_res.status_code == 200

    # Refresh token is now revoked
    refresh_res = auth_client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": tokens["refresh_token"]},
    )
    assert refresh_res.status_code == 401


# ============================================================================
# 5. RBAC, Project Membership & Cross-Project IDOR Protection
# ============================================================================

def test_project_membership_rbac_and_idor_protection(auth_client: TestClient):
    """Verifies project ownership, membership roles, and cross-project IDOR protection."""
    owner_tok = _register_and_login(auth_client, "owner@autoops.dev", "Owner")
    dev_tok = _register_and_login(auth_client, "dev@autoops.dev", "Developer")
    viewer_tok = _register_and_login(auth_client, "viewer@autoops.dev", "Viewer")
    outsider_tok = _register_and_login(auth_client, "outsider@autoops.dev", "Outsider")

    owner_id = owner_tok["user"]["id"]
    dev_id = dev_tok["user"]["id"]
    viewer_id = viewer_tok["user"]["id"]
    outsider_id = outsider_tok["user"]["id"]

    db_manager: DatabaseManager = auth_client.app.state.db_manager
    with db_manager.session_scope() as session:
        svc = EngineeringPersistenceService(session)
        proj_a = svc.create_project(name="Project Alpha", owner_user_id=owner_id)
        proj_b = svc.create_project(name="Project Beta", owner_user_id=outsider_id)
        ws_a = svc.create_workspace(project_id=proj_a.id, name="ws-alpha")
        task_a = svc.create_task(project_id=proj_a.id, workspace_id=ws_a.id, title="Task A", task_type="debugging")
        run_a = svc.start_agent_run(task_id=task_a.id, agent_name="debug_agent")
        approval_a = svc.request_approval(task_id=task_a.id, agent_run_id=run_a.id, requested_action="edit", proposed_changes_summary="Fix")
        report_a = svc.create_investigation_report(task_id=task_a.id, agent_run_id=run_a.id, report_type="rca", title="RCA", summary="Root cause")
        proj_a_id, proj_b_id = proj_a.id, proj_b.id
        ws_a_id, task_a_id, run_a_id, approval_a_id, report_a_id = (
            ws_a.id,
            task_a.id,
            run_a.id,
            approval_a.id,
            report_a.id,
        )

    owner_headers = {"Authorization": f"Bearer {owner_tok['access_token']}"}
    dev_headers = {"Authorization": f"Bearer {dev_tok['access_token']}"}
    viewer_headers = {"Authorization": f"Bearer {viewer_tok['access_token']}"}
    outsider_headers = {"Authorization": f"Bearer {outsider_tok['access_token']}"}

    # Owner assigns developer & viewer to Project Alpha
    add_dev = auth_client.post(
        f"/api/v1/projects/{proj_a_id}/members",
        json={"user_id": dev_id, "role": "developer"},
        headers=owner_headers,
    )
    assert add_dev.status_code == 200

    add_viewer = auth_client.post(
        f"/api/v1/projects/{proj_a_id}/members",
        json={"user_id": viewer_id, "role": "viewer"},
        headers=owner_headers,
    )
    assert add_viewer.status_code == 200

    # Outsider cannot list Project Alpha members (403)
    assert auth_client.get(f"/api/v1/projects/{proj_a_id}/members", headers=outsider_headers).status_code == 403

    # Developer & Viewer can list members, but CANNOT add/remove members (403)
    assert auth_client.get(f"/api/v1/projects/{proj_a_id}/members", headers=dev_headers).status_code == 200
    assert auth_client.get(f"/api/v1/projects/{proj_a_id}/members", headers=viewer_headers).status_code == 200
    assert (
        auth_client.post(
            f"/api/v1/projects/{proj_a_id}/members",
            json={"user_id": outsider_id, "role": "developer"},
            headers=dev_headers,
        ).status_code
        == 403
    )

    # Cannot downgrade or remove project owner
    assert (
        auth_client.post(
            f"/api/v1/projects/{proj_a_id}/members",
            json={"user_id": owner_id, "role": "viewer"},
            headers=owner_headers,
        ).status_code
        == 403
    )
    assert auth_client.delete(f"/api/v1/projects/{proj_a_id}/members/{owner_id}", headers=owner_headers).status_code == 403

    # Service-level IDOR and permission checks
    with db_manager.session_scope() as session:
        authz = AuthorizationService(session)
        dev_user = session.get(User, dev_id)
        viewer_user = session.get(User, viewer_id)
        outsider_user = session.get(User, outsider_id)

        # Viewer has read access to report, but CANNOT create tasks or review approvals
        assert authz.verify_report_access(viewer_user, report_a_id, Permission.REPORT_VIEW).id == report_a_id
        with pytest.raises(AuthorizationError):
            authz.verify_task_access(viewer_user, task_a_id, Permission.TASK_CREATE)
        with pytest.raises(AuthorizationError):
            authz.verify_approval_access(viewer_user, approval_a_id, Permission.APPROVAL_REVIEW)

        # Developer can update task, but CANNOT manage workspace or review approvals
        assert authz.verify_task_access(dev_user, task_a_id, Permission.TASK_UPDATE).id == task_a_id
        with pytest.raises(AuthorizationError):
            authz.verify_workspace_access(dev_user, ws_a_id, Permission.WORKSPACE_MANAGE)

        # Outsider has NO access to any Project Alpha resource (IDOR blocked)
        for fn, rid, perm in [
            (authz.verify_workspace_access, ws_a_id, Permission.PROJECT_READ),
            (authz.verify_task_access, task_a_id, Permission.PROJECT_READ),
            (authz.verify_agent_run_access, run_a_id, Permission.AGENT_RUN_VIEW),
            (authz.verify_approval_access, approval_a_id, Permission.PROJECT_READ),
            (authz.verify_report_access, report_a_id, Permission.REPORT_VIEW),
        ]:
            with pytest.raises(AuthorizationError):
                fn(outsider_user, rid, perm)

        # Cross-project IDOR: even owner of Project Alpha cannot access Alpha task under Project Beta ID
        owner_user = session.get(User, owner_id)
        with pytest.raises(AuthorizationError):
            authz.verify_task_access(owner_user, task_a_id, Permission.PROJECT_READ, expected_project_id=proj_b_id)


def test_admin_platform_permissions():
    """Verifies Admin platform role vs non-admin privilege boundaries."""
    admin = User(email="admin@autoops.dev", display_name="Admin", role=PlatformRole.ADMIN.value, is_active=True)
    dev = User(email="dev@autoops.dev", display_name="Dev", role=PlatformRole.DEVELOPER.value, is_active=True)

    AuthorizationService.require_platform_permission(admin, Permission.MANAGE_USERS)
    with pytest.raises(AuthorizationError):
        AuthorizationService.require_platform_permission(dev, Permission.MANAGE_USERS)


# ============================================================================
# 6. Alembic Migration Preserving Existing Records
# ============================================================================

def test_alembic_auth_migration_preserves_existing_data(tmp_path: Path, monkeypatch):
    """Verifies Phase 9.3 migration upgrades cleanly while preserving existing users & projects."""
    db_file = tmp_path / "migrate_93.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)

    # Upgrade to Phase 9.2 initial schema
    command.upgrade(cfg, "03657124bf26")

    # Insert pre-existing Phase 9.2 user and project
    mgr = DatabaseManager(database_url=db_url)
    try:
        with mgr.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO users (id, email, display_name, is_active, created_at, updated_at) "
                    "VALUES ('u-legacy', 'legacy@autoops.dev', 'Legacy User', 1, '2026-01-01', '2026-01-01')"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO projects (id, name, owner_user_id, status, created_at, updated_at) "
                    "VALUES ('p-legacy', 'Legacy Project', 'u-legacy', 'active', '2026-01-01', '2026-01-01')"
                )
            )
    finally:
        mgr.dispose()

    # Upgrade to Phase 9.3 head
    command.upgrade(cfg, "head")

    mgr_after = DatabaseManager(database_url=db_url)
    try:
        with mgr_after.engine.connect() as conn:
            row = conn.execute(text("SELECT email, role FROM users WHERE id = 'u-legacy'")).fetchone()
            assert row is not None
            assert row[0] == "legacy@autoops.dev"
            assert row[1] == "developer"

            proj = conn.execute(text("SELECT name FROM projects WHERE id = 'p-legacy'")).fetchone()
            assert proj is not None and proj[0] == "Legacy Project"
    finally:
        mgr_after.dispose()

    # Verify reversible downgrade
    command.downgrade(cfg, "03657124bf26")
    command.upgrade(cfg, "head")


# ============================================================================
# 7. Existing Health Endpoints & JWT Log Redaction
# ============================================================================

def test_existing_health_and_status_endpoints_remain_functional(auth_client: TestClient):
    """Verifies Phase 9.1/9.2 health & status endpoints remain green and report Phase 9.3."""
    assert auth_client.get("/health").status_code == 200
    assert auth_client.get("/api/v1/health").status_code == 200

    status_res = auth_client.get("/api/v1/status")
    assert status_res.status_code == 200
    data = status_res.json()
    assert "9.3" in data["completed_phases"]
    assert "auth" in data["subsystems"]
    assert data["subsystems"]["auth"]["details"]["credential_hashing"] == "argon2id"
    assert _TEST_JWT_SECRET not in status_res.text


def test_sanitizing_formatter_redacts_jwts(auth_settings: BackendSettings):
    """Ensures JWTs are redacted if accidentally passed to logger."""
    token = create_access_token("u-1", "developer", auth_settings)
    formatter = SanitizingFormatter("%(levelname)s: %(message)s")
    record = logging.LogRecord(
        name="auth_log",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=f"Authorization token={token}",
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    assert token not in formatted
    assert "[REDACTED" in formatted
