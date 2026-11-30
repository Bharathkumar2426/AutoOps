"""patcher.py - Safe Code Patching, Unified Diffing, and Rollback Engine.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.4)

Provides:
- ProposedPatch: Reviewable code modification package with unified diff and rationale.
- PatchApplicationResult: Structured audit outcome of a patch application or rollback.
- SafePatcher: Strictly gated patch applicator requiring explicit human approval,
  enforcing workspace bounds, creating automatic backups, and supporting rollback.
- PatchApplicationError: Raised on invalid patch, missing approval, or failed application.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import difflib
import time
import os
import uuid
import logging

from .workspace import AuthorizedWorkspace
from ..safety.approvals import HumanApprovalManager, ApprovalRequest, ActionType, RiskLevel
from ..safety.audit import AuditLogger, AuditEventType

logger = logging.getLogger(__name__)


class PatchApplicationError(RuntimeError):
    """Raised when patch application fails or is attempted without approval."""
    pass


@dataclass
class ProposedPatch:
    """
    Reviewable proposed code patch.
    """
    patch_id: str
    file_path: str  # Relative to workspace root
    original_content: str
    modified_content: str
    unified_diff: str
    explanation: str
    expected_impact: str
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes proposed patch to dictionary."""
        return {
            "patch_id": self.patch_id,
            "file_path": self.file_path,
            "original_content": self.original_content,
            "modified_content": self.modified_content,
            "unified_diff": self.unified_diff,
            "explanation": self.explanation,
            "expected_impact": self.expected_impact,
            "created_at": self.created_at,
        }


@dataclass
class BackupRecord:
    """Backup record of a file before patch application."""
    backup_id: str
    patch_id: str
    safe_abs_path: str
    file_path: str
    original_content: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class PatchApplicationResult:
    """Result of an approved patch application or rollback."""
    patch_id: str
    file_path: str
    status: str  # "applied", "failed", "rolled_back"
    backup_id: Optional[str] = None
    error: Optional[str] = None
    applied_at: float = field(default_factory=time.time)

    @property
    def is_success(self) -> bool:
        return self.status == "applied" and self.error is None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes result to dictionary."""
        return {
            "patch_id": self.patch_id,
            "file_path": self.file_path,
            "status": self.status,
            "backup_id": self.backup_id,
            "error": self.error,
            "applied_at": self.applied_at,
        }


class SafePatcher:
    """
    Controlled patch application engine.
    
    Security Invariants:
    1. NEVER writes to files without verified human approval (`ApprovalRequest.is_approved`).
    2. Validates target paths strictly against AuthorizedWorkspace boundaries.
    3. Automatically creates a recoverable backup before mutating any file.
    4. Supports automatic or manual rollback if tests or verification fail.
    5. Records all patch operations in the AuditLogger.
    """

    def __init__(
        self,
        workspace: AuthorizedWorkspace,
        approval_manager: HumanApprovalManager,
        audit_logger: Optional[AuditLogger] = None,
        backup_store_dir: Optional[str] = None,
    ) -> None:
        self.workspace = workspace
        self.approval_manager = approval_manager
        self.audit_logger = audit_logger
        self.backup_store_dir = backup_store_dir
        self._backups_by_patch: Dict[str, BackupRecord] = {}

    def create_proposed_patch(
        self,
        file_path: str,
        modified_content: str,
        explanation: str = "Targeted bugfix remediation patch",
        expected_impact: str = "Resolves runtime error while preserving existing contracts",
        task_id: str = "patch",
    ) -> ProposedPatch:
        """
        Builds a reviewable ProposedPatch with unified diff.
        Does NOT modify any files on disk.
        """
        safe_path = self.workspace.resolve_safe_path(file_path)
        rel_path = self.workspace.to_relative_path(safe_path)

        # Read original content if file exists
        if os.path.exists(safe_path):
            try:
                original_content = self.workspace.read_file(rel_path, task_id=task_id)
            except Exception as exc:
                raise PatchApplicationError(f"Cannot read original file '{file_path}': {exc}") from exc
        else:
            original_content = ""

        # Compute unified diff
        diff_lines = list(
            difflib.unified_diff(
                original_content.splitlines(keepends=True),
                modified_content.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
            )
        )
        unified_diff = "".join(diff_lines) or "No textual difference detected."

        patch = ProposedPatch(
            patch_id=f"patch_{uuid.uuid4().hex[:8]}",
            file_path=rel_path,
            original_content=original_content,
            modified_content=modified_content,
            unified_diff=unified_diff,
            explanation=explanation,
            expected_impact=expected_impact,
        )

        if self.audit_logger is not None:
            self.audit_logger.log(
                task_id=task_id,
                event_type=AuditEventType.PATCH_PROPOSED,
                actor_id="safe_patcher",
                action="create_proposed_patch",
                status="success",
                details={
                    "patch_id": patch.patch_id,
                    "file_path": rel_path,
                    "explanation": explanation,
                },
            )

        return patch

    def request_patch_approval(
        self,
        patch: ProposedPatch,
        task_id: str,
        requester_id: str = "debugging_agent",
        timeout_seconds: float = 300.0,
    ) -> ApprovalRequest:
        """
        Creates an explicit ApprovalRequest for the proposed patch.
        """
        req = self.approval_manager.request_approval(
            task_id=task_id,
            action_type=ActionType.PATCH_APPLY,
            description=f"Apply code remediation patch to '{patch.file_path}'",
            risk_level=RiskLevel.MEDIUM,
            risk_explanation=f"Explanation: {patch.explanation}. Impact: {patch.expected_impact}",
            requester_id=requester_id,
            target_path=patch.file_path,
            diff_content=patch.unified_diff,
            timeout_seconds=timeout_seconds,
            metadata={"patch_id": patch.patch_id},
        )

        if self.audit_logger is not None:
            self.audit_logger.log(
                task_id=task_id,
                event_type=AuditEventType.APPROVAL_REQUESTED,
                actor_id=requester_id,
                action="request_patch_approval",
                status="pending",
                details={
                    "request_id": req.request_id,
                    "patch_id": patch.patch_id,
                    "target_path": patch.file_path,
                },
            )

        return req

    def apply_approved_patch(
        self,
        patch: ProposedPatch,
        approval_request: ApprovalRequest,
        task_id: str = "patch",
    ) -> PatchApplicationResult:
        """
        Applies an approved patch to the target file.
        Strictly enforces human approval, creates backup, and writes content.
        """
        # 1. Approval Gate Enforcement
        if not approval_request.is_approved:
            err = (
                f"Patch '{patch.patch_id}' application denied: "
                f"approval request status is '{approval_request.status.value}' (must be 'approved')."
            )
            if self.audit_logger is not None:
                self.audit_logger.log(
                    task_id=task_id,
                    event_type=AuditEventType.SECURITY_VIOLATION,
                    actor_id="safe_patcher",
                    action="apply_patch_rejected",
                    status="rejected",
                    details={"patch_id": patch.patch_id, "error": err},
                )
            raise PatchApplicationError(err)

        # 2. Path Validation
        safe_path = self.workspace.resolve_safe_path(patch.file_path)

        # 3. Automatic Backup Creation
        backup_id = f"backup_{uuid.uuid4().hex[:8]}"
        backup = BackupRecord(
            backup_id=backup_id,
            patch_id=patch.patch_id,
            safe_abs_path=safe_path,
            file_path=patch.file_path,
            original_content=patch.original_content,
        )
        self._backups_by_patch[patch.patch_id] = backup

        # Optionally persist backup file to disk
        if self.backup_store_dir and os.path.exists(self.backup_store_dir):
            try:
                b_path = os.path.join(self.backup_store_dir, f"{backup_id}.bak")
                with open(b_path, "w", encoding="utf-8") as bf:
                    bf.write(patch.original_content)
            except Exception as exc:
                logger.debug("Could not write external backup file: %s", exc)

        # 4. Write Modified Content
        try:
            # Ensure parent directories exist
            os.makedirs(os.path.dirname(safe_path), exist_ok=True)
            with open(safe_path, "w", encoding="utf-8") as f:
                f.write(patch.modified_content)
        except Exception as exc:
            err = f"Failed to write patch to file '{patch.file_path}': {exc}"
            if self.audit_logger is not None:
                self.audit_logger.log(
                    task_id=task_id,
                    event_type=AuditEventType.PATCH_APPLIED,
                    actor_id="safe_patcher",
                    action="write_failure",
                    status="failed",
                    details={"patch_id": patch.patch_id, "error": err},
                )
            raise PatchApplicationError(err) from exc

        # 5. Audit Log
        if self.audit_logger is not None:
            self.audit_logger.log(
                task_id=task_id,
                event_type=AuditEventType.PATCH_APPLIED,
                actor_id=approval_request.decided_by or "human_operator",
                action="apply_approved_patch",
                status="success",
                details={
                    "patch_id": patch.patch_id,
                    "file_path": patch.file_path,
                    "backup_id": backup_id,
                    "approved_by": approval_request.decided_by,
                },
            )

        return PatchApplicationResult(
            patch_id=patch.patch_id,
            file_path=patch.file_path,
            status="applied",
            backup_id=backup_id,
        )

    def rollback(self, patch_id: str, task_id: str = "rollback") -> bool:
        """
        Restores a patched file to its exact pre-patch state using the backup record.
        """
        if patch_id not in self._backups_by_patch:
            raise KeyError(f"No backup record found for patch '{patch_id}'.")

        backup = self._backups_by_patch[patch_id]
        try:
            with open(backup.safe_abs_path, "w", encoding="utf-8") as f:
                f.write(backup.original_content)
        except Exception as exc:
            if self.audit_logger is not None:
                self.audit_logger.log(
                    task_id=task_id,
                    event_type=AuditEventType.PATCH_ROLLBACK,
                    actor_id="safe_patcher",
                    action="rollback_failure",
                    status="failed",
                    details={"patch_id": patch_id, "error": str(exc)},
                )
            raise PatchApplicationError(f"Rollback failed for patch '{patch_id}': {exc}") from exc

        if self.audit_logger is not None:
            self.audit_logger.log(
                task_id=task_id,
                event_type=AuditEventType.PATCH_ROLLBACK,
                actor_id="safe_patcher",
                action="rollback_success",
                status="success",
                details={"patch_id": patch_id, "file_path": backup.file_path, "backup_id": backup.backup_id},
            )

        return True
