"""rbac.py - Role-Based Access Control (RBAC) & Permission Model.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.3)
"""

from enum import Enum
from typing import Dict, FrozenSet


class PlatformRole(str, Enum):
    """Platform-wide user roles."""
    ADMIN = "admin"
    PROJECT_OWNER = "project_owner"
    DEVELOPER = "developer"
    VIEWER = "viewer"


class ProjectRole(str, Enum):
    """Project-scoped membership roles."""
    PROJECT_OWNER = "project_owner"
    DEVELOPER = "developer"
    VIEWER = "viewer"


class Permission(str, Enum):
    """Fine-grained platform and project permissions."""
    # Platform administration
    MANAGE_USERS = "manage_users"
    MANAGE_SETTINGS = "manage_settings"
    CREATE_PROJECT = "create_project"

    # Project-scoped permissions
    PROJECT_READ = "project_read"
    PROJECT_MANAGE = "project_manage"
    MANAGE_MEMBERS = "manage_members"
    WORKSPACE_MANAGE = "workspace_manage"
    TASK_CREATE = "task_create"
    TASK_UPDATE = "task_update"
    AGENT_RUN_VIEW = "agent_run_view"
    AGENT_RUN_EXECUTE = "agent_run_execute"
    APPROVAL_REVIEW = "approval_review"
    REPORT_VIEW = "report_view"
    REPORT_CREATE = "report_create"


PLATFORM_ROLE_PERMISSIONS: Dict[PlatformRole, FrozenSet[Permission]] = {
    PlatformRole.ADMIN: frozenset(Permission),
    PlatformRole.PROJECT_OWNER: frozenset({
        Permission.CREATE_PROJECT,
        Permission.PROJECT_READ,
        Permission.PROJECT_MANAGE,
        Permission.MANAGE_MEMBERS,
        Permission.WORKSPACE_MANAGE,
        Permission.TASK_CREATE,
        Permission.TASK_UPDATE,
        Permission.AGENT_RUN_VIEW,
        Permission.AGENT_RUN_EXECUTE,
        Permission.APPROVAL_REVIEW,
        Permission.REPORT_VIEW,
        Permission.REPORT_CREATE,
    }),
    PlatformRole.DEVELOPER: frozenset({
        Permission.CREATE_PROJECT,
        Permission.PROJECT_READ,
        Permission.TASK_CREATE,
        Permission.TASK_UPDATE,
        Permission.AGENT_RUN_VIEW,
        Permission.AGENT_RUN_EXECUTE,
        Permission.REPORT_VIEW,
        Permission.REPORT_CREATE,
    }),
    PlatformRole.VIEWER: frozenset({
        Permission.PROJECT_READ,
        Permission.AGENT_RUN_VIEW,
        Permission.REPORT_VIEW,
    }),
}


PROJECT_ROLE_PERMISSIONS: Dict[ProjectRole, FrozenSet[Permission]] = {
    ProjectRole.PROJECT_OWNER: frozenset({
        Permission.PROJECT_READ,
        Permission.PROJECT_MANAGE,
        Permission.MANAGE_MEMBERS,
        Permission.WORKSPACE_MANAGE,
        Permission.TASK_CREATE,
        Permission.TASK_UPDATE,
        Permission.AGENT_RUN_VIEW,
        Permission.AGENT_RUN_EXECUTE,
        Permission.APPROVAL_REVIEW,
        Permission.REPORT_VIEW,
        Permission.REPORT_CREATE,
    }),
    ProjectRole.DEVELOPER: frozenset({
        Permission.PROJECT_READ,
        Permission.TASK_CREATE,
        Permission.TASK_UPDATE,
        Permission.AGENT_RUN_VIEW,
        Permission.AGENT_RUN_EXECUTE,
        Permission.REPORT_VIEW,
        Permission.REPORT_CREATE,
    }),
    ProjectRole.VIEWER: frozenset({
        Permission.PROJECT_READ,
        Permission.AGENT_RUN_VIEW,
        Permission.REPORT_VIEW,
    }),
}


def has_platform_permission(role_name: str, permission: Permission) -> bool:
    """Checks whether a platform role grants the requested permission."""
    try:
        role = PlatformRole(role_name.strip().lower())
    except ValueError:
        return False
    return permission in PLATFORM_ROLE_PERMISSIONS.get(role, frozenset())


def has_project_permission(project_role_name: str, permission: Permission) -> bool:
    """Checks whether a project-level role grants the requested permission."""
    try:
        role = ProjectRole(project_role_name.strip().lower())
    except ValueError:
        return False
    return permission in PROJECT_ROLE_PERMISSIONS.get(role, frozenset())
