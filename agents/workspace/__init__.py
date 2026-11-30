"""__init__.py - Workspace Automation, Security, and Tool Execution Package.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.4)
"""

from .workspace import (
    AuthorizedWorkspace,
    UnauthorizedWorkspaceAccessError,
    FileSizeLimitExceededError,
)
from .command_runner import (
    ControlledCommandRunner,
    CommandExecutionResult,
    CommandSecurityViolation,
)
from .patcher import (
    SafePatcher,
    ProposedPatch,
    PatchApplicationResult,
    PatchApplicationError,
    BackupRecord,
)

__all__ = [
    "AuthorizedWorkspace",
    "UnauthorizedWorkspaceAccessError",
    "FileSizeLimitExceededError",
    "ControlledCommandRunner",
    "CommandExecutionResult",
    "CommandSecurityViolation",
    "SafePatcher",
    "ProposedPatch",
    "PatchApplicationResult",
    "PatchApplicationError",
    "BackupRecord",
]
