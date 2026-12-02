"""auth_service.py - Authentication & Project-Level Authorization Services.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""

from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple
from sqlalchemy.orm import Session

from ...config import BackendSettings
from ...security import (
    AuthenticationError,
    AuthorizationError,
    Permission,
    PlatformRole,
    ProjectRole,
    create_access_token,
    generate_refresh_token,
    has_platform_permission,
    has_project_permission,
    hash_password,
    hash_refresh_token,
    verify_password,
)
from ..base import generate_uuid, utc_now
from ..exceptions import DuplicateEntityError, EntityNotFoundError
from ..models import (
    AgentRun,
    ApprovalRequest,
    EngineeringTask,
    InvestigationReport,
    Project,
    ProjectMember,
    User,
    Workspace,
)
from ..repositories import (
    AgentRunRepository,
    ApprovalRepository,
    AuditRepository,
    ProjectMemberRepository,
    ProjectRepository,
    RefreshTokenRepository,
    ReportRepository,
    TaskRepository,
    UserRepository,
    WorkspaceRepository,
)


def _ensure_utc(dt: datetime) -> datetime:
    """Normalizes naive datetimes (e.g., from SQLite) to UTC."""
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


class AuthService:
    """Handles user registration, login, JWT issuance, refresh rotation, and logout."""

    _GENERIC_AUTH_ERROR = "Invalid email or password."
    _GENERIC_REFRESH_ERROR = "Invalid or expired refresh token."

    def __init__(self, session: Session, settings: BackendSettings) -> None:
        self.session = session
        self.settings = settings
        self.users = UserRepository(session)
        self.refresh_tokens = RefreshTokenRepository(session)
        self.audits = AuditRepository(session)

    def register_user(
        self,
        email: str,
        display_name: str,
        password: str,
    ) -> User:
        """
        Registers a new user with normalized email, Argon2id password hash,
        and default 'developer' role (prevents privilege escalation via mass assignment).
        """
        normalized_email = email.strip().lower() if isinstance(email, str) else ""
        if self.users.get_by_email(normalized_email) is not None:
            raise DuplicateEntityError("An account with this email already exists.")

        pw_hash = hash_password(password)
        user = User(
            email=normalized_email,
            display_name=display_name,
            password_hash=pw_hash,
            role=PlatformRole.DEVELOPER.value,
            is_active=True,
        )
        self.users.add(user)
        self.audits.record_event(
            actor_reference=user.id,
            action="auth.user_registered",
            resource_type="user",
            resource_id=user.id,
            event_details={"role": user.role},
        )
        self.session.commit()
        return user

    def _issue_token_pair(
        self,
        user: User,
        family_id: Optional[str] = None,
    ) -> Tuple[str, str, int, str]:
        """Issues an access JWT and a persisted hashed refresh token."""
        access_token = create_access_token(
            user_id=user.id,
            role=user.role,
            settings=self.settings,
        )
        raw_refresh = generate_refresh_token()
        refresh_hash = hash_refresh_token(raw_refresh)
        expires_at = utc_now() + timedelta(days=self.settings.jwt_refresh_token_expire_days)

        token_record = self.refresh_tokens.create(
            user_id=user.id,
            token_hash=refresh_hash,
            expires_at=expires_at,
            family_id=family_id or generate_uuid(),
        )
        expires_in = self.settings.jwt_access_token_expire_minutes * 60
        return access_token, raw_refresh, expires_in, token_record.id

    def login(self, email: str, password: str) -> Tuple[User, str, str, int]:
        """
        Authenticates a user using email and password, returning generic errors
        to prevent user enumeration.
        """
        normalized_email = email.strip().lower() if isinstance(email, str) else ""
        user = self.users.get_by_email(normalized_email)

        if user is None:
            # Mitigate timing-based user enumeration
            verify_password(password, None)
            raise AuthenticationError(self._GENERIC_AUTH_ERROR)

        if not verify_password(password, user.password_hash):
            self.audits.record_event(
                actor_reference=user.id,
                action="auth.login_failed",
                resource_type="user",
                resource_id=user.id,
                event_details={"reason": "invalid_credentials"},
            )
            self.session.commit()
            raise AuthenticationError(self._GENERIC_AUTH_ERROR)

        if not user.is_active:
            self.audits.record_event(
                actor_reference=user.id,
                action="auth.login_failed",
                resource_type="user",
                resource_id=user.id,
                event_details={"reason": "inactive_account"},
            )
            self.session.commit()
            raise AuthenticationError(self._GENERIC_AUTH_ERROR)

        user.last_login_at = utc_now()
        access_token, raw_refresh, expires_in, _token_id = self._issue_token_pair(user)
        self.audits.record_event(
            actor_reference=user.id,
            action="auth.login_succeeded",
            resource_type="user",
            resource_id=user.id,
            event_details={},
        )
        self.session.commit()
        return user, access_token, raw_refresh, expires_in

    def refresh_session(self, raw_refresh_token: str) -> Tuple[User, str, str, int]:
        """
        Rotates a valid refresh token and detects refresh-token reuse.
        If a previously rotated/revoked token is replayed, revokes the entire token family.
        """
        if not raw_refresh_token or not isinstance(raw_refresh_token, str):
            raise AuthenticationError(self._GENERIC_REFRESH_ERROR)

        token_hash = hash_refresh_token(raw_refresh_token)
        stored = self.refresh_tokens.get_by_hash(token_hash)
        if stored is None:
            raise AuthenticationError(self._GENERIC_REFRESH_ERROR)

        # Replay / reuse detection
        if stored.revoked_at is not None:
            self.refresh_tokens.revoke_family(stored.family_id)
            self.audits.record_event(
                actor_reference=stored.user_id,
                action="auth.refresh_token_reuse_detected",
                resource_type="refresh_token_family",
                resource_id=stored.family_id,
                event_details={"revoked_token_id": stored.id},
            )
            self.session.commit()
            raise AuthenticationError(self._GENERIC_REFRESH_ERROR)

        if _ensure_utc(stored.expires_at) <= utc_now():
            self.refresh_tokens.revoke_token(stored.id)
            self.session.commit()
            raise AuthenticationError(self._GENERIC_REFRESH_ERROR)

        user = self.users.get_by_id(stored.user_id)
        if user is None or not user.is_active:
            self.refresh_tokens.revoke_family(stored.family_id)
            self.session.commit()
            raise AuthenticationError(self._GENERIC_REFRESH_ERROR)

        access_token, new_raw_refresh, expires_in, new_token_id = self._issue_token_pair(
            user=user,
            family_id=stored.family_id,
        )
        self.refresh_tokens.revoke_token(stored.id, replaced_by_token_id=new_token_id)
        self.audits.record_event(
            actor_reference=user.id,
            action="auth.token_refreshed",
            resource_type="user",
            resource_id=user.id,
            event_details={"family_id": stored.family_id},
        )
        self.session.commit()
        return user, access_token, new_raw_refresh, expires_in

    def logout(self, user: User, raw_refresh_token: Optional[str] = None) -> None:
        """Revokes the supplied refresh token (or all active tokens for the user if omitted)."""
        if raw_refresh_token:
            token_hash = hash_refresh_token(raw_refresh_token)
            stored = self.refresh_tokens.get_by_hash(token_hash)
            if stored is not None:
                if stored.user_id != user.id:
                    raise AuthorizationError("Cannot revoke a token belonging to another user.")
                self.refresh_tokens.revoke_token(stored.id)
        else:
            self.refresh_tokens.revoke_all_for_user(user.id)

        self.audits.record_event(
            actor_reference=user.id,
            action="auth.logout",
            resource_type="user",
            resource_id=user.id,
            event_details={},
        )
        self.session.commit()


class AuthorizationService:
    """
    Centralized RBAC & project-level access control service (IDOR protection).
    """

    def __init__(self, session: Session) -> None:
        self.session = session
        self.projects = ProjectRepository(session)
        self.members = ProjectMemberRepository(session)
        self.workspaces = WorkspaceRepository(session)
        self.tasks = TaskRepository(session)
        self.agent_runs = AgentRunRepository(session)
        self.approvals = ApprovalRepository(session)
        self.reports = ReportRepository(session)
        self.users = UserRepository(session)
        self.audits = AuditRepository(session)

    @staticmethod
    def require_platform_permission(user: User, permission: Permission) -> None:
        if not user.is_active:
            raise AuthorizationError("Inactive user account.")
        if not has_platform_permission(user.role, permission):
            raise AuthorizationError("Insufficient platform permissions.")

    def get_effective_project_role(self, user: User, project: Project) -> Optional[str]:
        """Resolves a user's effective role on a given project."""
        if user.role == PlatformRole.ADMIN.value:
            return ProjectRole.PROJECT_OWNER.value
        if project.owner_user_id == user.id:
            return ProjectRole.PROJECT_OWNER.value
        membership = self.members.get_membership(project.id, user.id)
        return membership.role if membership is not None else None

    def verify_project_access(
        self,
        user: User,
        project_id: str,
        permission: Permission,
    ) -> Project:
        """
        Verifies the user has the requested permission on `project_id`.
        Raises AuthorizationError on unauthorized or non-member access (prevents IDOR).
        """
        if not user.is_active:
            raise AuthorizationError("Inactive user account.")

        project = self.projects.get_by_id(project_id)
        if project is None:
            if user.role == PlatformRole.ADMIN.value:
                raise EntityNotFoundError(f"Project '{project_id}' not found.")
            # Non-admins receive generic 403 to prevent project ID enumeration
            raise AuthorizationError("You do not have access to this project.")

        effective_role = self.get_effective_project_role(user, project)
        if effective_role is None or not has_project_permission(effective_role, permission):
            raise AuthorizationError("Insufficient permissions for this project.")

        return project

    def verify_workspace_access(
        self,
        user: User,
        workspace_id: str,
        permission: Permission,
        expected_project_id: Optional[str] = None,
    ) -> Workspace:
        ws = self.workspaces.get_by_id(workspace_id)
        if ws is None:
            raise AuthorizationError("You do not have access to this resource.")
        if expected_project_id is not None and ws.project_id != expected_project_id:
            raise AuthorizationError("Resource does not belong to the specified project.")
        self.verify_project_access(user, ws.project_id, permission)
        return ws

    def verify_task_access(
        self,
        user: User,
        task_id: str,
        permission: Permission,
        expected_project_id: Optional[str] = None,
    ) -> EngineeringTask:
        task = self.tasks.get_by_id(task_id)
        if task is None:
            raise AuthorizationError("You do not have access to this resource.")
        if expected_project_id is not None and task.project_id != expected_project_id:
            raise AuthorizationError("Resource does not belong to the specified project.")
        self.verify_project_access(user, task.project_id, permission)
        return task

    def verify_agent_run_access(
        self,
        user: User,
        run_id: str,
        permission: Permission,
        expected_project_id: Optional[str] = None,
    ) -> AgentRun:
        run = self.agent_runs.get_by_id(run_id)
        if run is None:
            raise AuthorizationError("You do not have access to this resource.")
        if expected_project_id is not None and run.project_id != expected_project_id:
            raise AuthorizationError("Resource does not belong to the specified project.")
        self.verify_project_access(user, run.project_id, permission)
        return run

    def verify_approval_access(
        self,
        user: User,
        approval_id: str,
        permission: Permission,
        expected_project_id: Optional[str] = None,
    ) -> ApprovalRequest:
        approval = self.approvals.get_by_id(approval_id)
        if approval is None:
            raise AuthorizationError("You do not have access to this resource.")
        task = self.tasks.get_by_id(approval.task_id)
        if task is None:
            raise AuthorizationError("You do not have access to this resource.")
        if expected_project_id is not None and task.project_id != expected_project_id:
            raise AuthorizationError("Resource does not belong to the specified project.")
        self.verify_project_access(user, task.project_id, permission)
        return approval

    def verify_report_access(
        self,
        user: User,
        report_id: str,
        permission: Permission,
        expected_project_id: Optional[str] = None,
    ) -> InvestigationReport:
        report = self.reports.get_by_id(report_id)
        if report is None:
            raise AuthorizationError("You do not have access to this resource.")
        if expected_project_id is not None and report.project_id != expected_project_id:
            raise AuthorizationError("Resource does not belong to the specified project.")
        self.verify_project_access(user, report.project_id, permission)
        return report

    def add_or_update_project_member(
        self,
        actor: User,
        project_id: str,
        target_user_id: str,
        role: str,
    ) -> ProjectMember:
        """
        Adds or updates a project member's role.
        Requires MANAGE_MEMBERS on the project and prevents ownership transfer or admin escalation.
        """
        project = self.verify_project_access(actor, project_id, Permission.MANAGE_MEMBERS)

        normalized_role = role.strip().lower()
        if normalized_role not in {r.value for r in ProjectRole}:
            raise AuthorizationError(f"Invalid project role '{role}'.")
        if target_user_id == project.owner_user_id and normalized_role != ProjectRole.PROJECT_OWNER.value:
            raise AuthorizationError("Cannot downgrade the project owner's role.")

        target_user = self.users.get_by_id(target_user_id)
        if target_user is None or not target_user.is_active:
            raise EntityNotFoundError(f"Target user '{target_user_id}' not found.")

        existing = self.members.get_membership(project.id, target_user_id)
        if existing is not None:
            existing.role = normalized_role
            self.members.flush()
            member = existing
        else:
            member = self.members.add_member(project.id, target_user_id, role=normalized_role)

        self.audits.record_event(
            project_id=project.id,
            actor_reference=actor.id,
            action="project.member_assigned",
            resource_type="project_member",
            resource_id=member.id,
            event_details={"target_user_id": target_user_id, "role": normalized_role},
        )
        self.session.commit()
        return member

    def remove_project_member(
        self,
        actor: User,
        project_id: str,
        target_user_id: str,
    ) -> None:
        project = self.verify_project_access(actor, project_id, Permission.MANAGE_MEMBERS)
        if target_user_id == project.owner_user_id:
            raise AuthorizationError("Cannot remove the project owner from the project.")

        existing = self.members.get_membership(project.id, target_user_id)
        if existing is None:
            raise EntityNotFoundError(f"Membership for user '{target_user_id}' not found.")

        member_id = existing.id
        self.members.delete(existing)
        self.audits.record_event(
            project_id=project.id,
            actor_reference=actor.id,
            action="project.member_removed",
            resource_type="project_member",
            resource_id=member_id,
            event_details={"target_user_id": target_user_id},
        )
        self.session.commit()

    def list_project_members(self, actor: User, project_id: str) -> List[ProjectMember]:
        self.verify_project_access(actor, project_id, Permission.PROJECT_READ)
        return self.members.list_by_project(project_id)
