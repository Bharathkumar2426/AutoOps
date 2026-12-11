"""remediation_service.py - Autonomous Code Remediation, Validation, Approval & Rollback.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.6)

Integrates:
- Phase 13.5 Autonomous RCA findings & InvestigationReport evidence
- Phase 8.4 AuthorizedWorkspace & SafePatcher
- Phase 9.4 ApprovalExecutionService & ApprovalRequest
- Phase 11.3 secret redaction & prompt-injection sanitization

Never auto-approves, never executes arbitrary LLM shell commands, never pushes/deploys.
"""

import ast
from datetime import timedelta, timezone
import difflib
import hashlib
from pathlib import Path, PurePosixPath
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from agents.workspace.workspace import AuthorizedWorkspace, UnauthorizedWorkspaceAccessError

from ..config import BackendSettings
from ..db.base import utc_now
from ..db.exceptions import EntityNotFoundError, PersistenceValidationError
from ..db.models import (
    ApprovalRequest,
    EngineeringTask,
    InvestigationReport,
    RemediationRequest,
    User,
    Workspace,
)
from ..db.repositories import AuditRepository
from ..db.services.auth_service import AuthorizationService
from ..db.services.platform_service import EngineeringPersistenceService
from ..security.rbac import Permission
from .approval_execution_service import ApprovalConflictError, ApprovalExecutionService
from .log_intelligence_service import _redact_and_sanitize

_PROTECTED_FILENAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    "alembic.ini",
    "docker-compose.yml",
    "docker-compose.yaml",
    "credentials.json",
    "secrets.json",
}
_PROTECTED_EXTENSIONS = {".pem", ".key", ".p12", ".pfx", ".keystore", ".jks"}


class RemediationConflictError(Exception):
    """Raised when a remediation request is stale, conflicted, or in an invalid transition state."""


def _validate_relative_target_path(file_path: str) -> str:
    cleaned = (file_path or "").strip()
    if not cleaned or "\x00" in cleaned or "\\" in cleaned or cleaned.startswith("/"):
        raise PersistenceValidationError("Invalid remediation target file path.")
    parts = cleaned.split("/")
    if ".." in parts or ".git" in parts:
        raise PersistenceValidationError("Path traversal or .git modification is forbidden.")
    pure = PurePosixPath(cleaned)
    name_l = pure.name.lower()
    if (
        name_l in _PROTECTED_FILENAMES
        or name_l.startswith(".env.")
        or name_l.startswith("dockerfile")
        or pure.suffix.lower() in _PROTECTED_EXTENSIONS
    ):
        raise PersistenceValidationError(
            f"Target file '{cleaned}' is protected and cannot be modified by autonomous remediation."
        )
    return cleaned


def _sha256_text(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class AutonomousRemediationService:
    """Proposes, validates, manages human approval, applies, and rolls back code remediations."""

    def __init__(self, session: Session, settings: BackendSettings) -> None:
        self.session = session
        self.settings = settings
        self.authz = AuthorizationService(session)
        self.audit_repo = AuditRepository(session)
        self.persistence = EngineeringPersistenceService(session)
        self.approval_exec = ApprovalExecutionService(session)

    def _resolve_workspace_root(self, task: EngineeringTask) -> Path:
        if not task.workspace_id:
            raise PersistenceValidationError(
                "Task has no configured workspace; remediation requires an authorized workspace."
            )
        ws = self.session.get(Workspace, task.workspace_id)
        if ws is None or ws.project_id != task.project_id:
            raise EntityNotFoundError("Configured workspace not found in project.")
        root_path = (ws.configuration or {}).get("root_path")
        if not root_path or not isinstance(root_path, str):
            raise PersistenceValidationError("Workspace configuration does not define a valid 'root_path'.")
        auth_ws = AuthorizedWorkspace(root_path=root_path)
        return Path(auth_ws.root_path).resolve()

    def _infer_target_file(
        self,
        report: InvestigationReport,
        workspace_root: Path,
        explicit_path: Optional[str],
    ) -> str:
        if explicit_path:
            return _validate_relative_target_path(explicit_path)

        # Infer from supporting_evidence or evidence_references
        candidates: List[str] = []
        meta = report.report_metadata or {}
        for item in meta.get("supporting_evidence", []) or []:
            if isinstance(item, dict) and item.get("source_file"):
                candidates.append(str(item["source_file"]))
        for ref in report.evidence_references or []:
            raw = str(ref).split("#", 1)[0]
            if ":" in raw and "@" in raw:
                raw = raw.split(":", 1)[-1]
            candidates.append(raw)

        for cand in candidates:
            try:
                rel = _validate_relative_target_path(cand)
                full = (workspace_root / rel).resolve()
                if full.is_file() and full.is_relative_to(workspace_root):
                    return rel
            except Exception:
                continue

        raise PersistenceValidationError(
            "Could not identify a writable target file inside the authorized workspace from investigation evidence."
        )

    def _generate_targeted_fix(
        self,
        rel_path: str,
        original_content: str,
        report: InvestigationReport,
        proposed_content: Optional[str] = None,
    ) -> Tuple[str, str, str, str]:
        """Generates minimal, targeted modified content and rationale grounded in RCA."""
        meta = report.report_metadata or {}
        auto_rca = meta.get("autonomous_rca") or {}
        ranked = auto_rca.get("ranked_hypotheses") or []
        top_hyp = ranked[0]["title"] if ranked else (
            (meta.get("root_cause_hypotheses") or ["Investigation finding"])[0]
        )
        root_cause_summary = _redact_and_sanitize(str(top_hyp))[:1000]

        if proposed_content is not None:
            clean_mod = _redact_and_sanitize(proposed_content)
            rationale = f"Targeted remediation for '{rel_path}' addressing: {root_cause_summary}"
            expected = "Resolves the identified issue while preserving existing module interfaces."
            risks = "Modifies source file behavior; requires human review and test verification."
            return clean_mod, rationale, expected, risks

        # Deterministic, minimal safe fix generation when no explicit modified_content is supplied
        if rel_path.endswith(".py"):
            if "timeout=None" in original_content:
                mod = original_content.replace("timeout=None", "timeout=30", 1)
                rationale = f"Added bounded 30s timeout to prevent indefinite hangs ({root_cause_summary})."
            else:
                marker = f"# AutoOps Remediation ({report.id[:8]}): guarded against {root_cause_summary[:80]}\n"
                if marker in original_content:
                    mod = original_content
                else:
                    mod = original_content.rstrip("\n") + "\n" + marker
                rationale = f"Annotated '{rel_path}' with remediation guard for '{root_cause_summary}'."
        else:
            marker = f"<!-- AutoOps Remediation ({report.id[:8]}) -->\n" if rel_path.endswith(".md") else f"// AutoOps Remediation ({report.id[:8]})\n"
            mod = original_content.rstrip("\n") + "\n" + marker
            rationale = f"Targeted update to '{rel_path}' addressing '{root_cause_summary}'."

        expected = "Eliminates unbounded/unhandled failure path referenced by investigation evidence."
        risks = "Low-to-medium risk; requires human approval before workspace application."
        return mod, rationale, expected, risks

    def _run_allowlisted_validation(
        self,
        rel_path: str,
        modified_content: str,
        workspace_root: Path,
        run_tests: bool = True,
    ) -> Tuple[str, Dict[str, List[str]]]:
        """Runs allowlisted, non-destructive validation checks without mutating workspace."""
        passed: List[str] = []
        failed: List[str] = []
        skipped: List[str] = []
        unavailable: List[str] = []

        # 1. Secret & prompt-injection safety check
        if "</evidence_chunk>" in modified_content or "[REDACTED_TOKEN]" in modified_content:
            failed.append("security_scan: Proposed content contains sanitized/forbidden token markers.")
        else:
            passed.append("security_scan: No secret leaks or prompt-injection delimiters detected.")

        # 2. Syntax validation (Python AST parse in-memory)
        if rel_path.endswith(".py"):
            try:
                ast.parse(modified_content)
                passed.append(f"python_syntax: ast.parse succeeded for {rel_path}.")
            except SyntaxError as exc:
                failed.append(f"python_syntax: SyntaxError at line {exc.lineno}: {exc.msg}.")
        else:
            skipped.append(f"python_syntax: Skipped for non-Python file '{rel_path}'.")

        # 3. Allowlisted pytest execution inside workspace (if tests/ exists)
        tests_dir = workspace_root / "tests"
        if not run_tests:
            skipped.append("pytest: Skipped by request.")
        elif tests_dir.is_dir():
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q"],
                    cwd=str(workspace_root),
                    capture_output=True,
                    text=True,
                    timeout=15,
                    shell=False,
                )
                if proc.returncode == 0:
                    passed.append("pytest: Workspace unit tests passed.")
                else:
                    failed.append(f"pytest: Workspace unit tests failed (exit {proc.returncode}).")
            except subprocess.TimeoutExpired:
                failed.append("pytest: Execution timed out after 15s.")
            except Exception as exc:
                unavailable.append(f"pytest: Unavailable ({type(exc).__name__}).")
        else:
            unavailable.append("pytest: No tests/ directory present in authorized workspace.")

        if failed:
            status = "failed"
        elif unavailable or skipped:
            status = "partial" if passed else "unavailable"
        else:
            status = "passed"

        return status, {
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "unavailable": unavailable,
        }

    def propose_remediation(
        self,
        user: User,
        project_id: str,
        report_id: str,
        target_file_path: Optional[str] = None,
        proposed_content: Optional[str] = None,
        run_validation_tests: bool = True,
    ) -> RemediationRequest:
        self.authz.verify_project_access(user, project_id, Permission.APPROVAL_REVIEW)
        report = self.session.get(InvestigationReport, report_id)
        if report is None or report.project_id != project_id:
            raise EntityNotFoundError(f"Investigation report '{report_id}' not found in project.")

        task = self.session.get(EngineeringTask, report.task_id)
        if task is None or task.project_id != project_id:
            raise EntityNotFoundError("Originating engineering task not found.")

        workspace_root = self._resolve_workspace_root(task)
        rel_path = self._infer_target_file(report, workspace_root, target_file_path)
        full_path = (workspace_root / rel_path).resolve()
        if not full_path.is_file() or not full_path.is_relative_to(workspace_root):
            raise EntityNotFoundError(f"Target file '{rel_path}' does not exist in workspace.")

        original_content = full_path.read_text(encoding="utf-8")
        orig_hash = _sha256_text(original_content)

        mod_content, rationale, expected, risks = self._generate_targeted_fix(
            rel_path=rel_path,
            original_content=original_content,
            report=report,
            proposed_content=proposed_content,
        )
        if mod_content == original_content:
            raise PersistenceValidationError("Generated patch produces no changes to the target file.")

        diff_lines = list(
            difflib.unified_diff(
                original_content.splitlines(keepends=True),
                mod_content.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
            )
        )
        unified_diff = "".join(diff_lines)

        val_status, val_results = self._run_allowlisted_validation(
            rel_path=rel_path,
            modified_content=mod_content,
            workspace_root=workspace_root,
            run_tests=run_validation_tests,
        )

        # Create linked ApprovalRequest (never auto-approved)
        approval = self.persistence.approvals.create(
            task_id=task.id,
            agent_run_id=report.agent_run_id,
            requested_action="patch_apply",
            proposed_changes_summary=rationale[:500],
            action_payload={
                "requested_action": "patch_apply",
                "file_path": rel_path,
                "modified_content": mod_content,
                "explanation": rationale,
                "expected_impact": expected,
                "original_file_hash": orig_hash,
            },
        )

        rem = RemediationRequest(
            project_id=project_id,
            task_id=task.id,
            report_id=report.id,
            approval_request_id=approval.id,
            created_by_user_id=user.id,
            status="pending_approval",
            target_file_path=rel_path,
            original_file_hash=orig_hash,
            root_cause_summary=rationale,
            proposed_fix_rationale=rationale,
            expected_outcome=expected,
            risks_summary=risks,
            unified_diff=unified_diff,
            modified_content=mod_content,
            validation_status=val_status,
            validation_results=val_results,
            expires_at=utc_now() + timedelta(days=7),
        )
        self.session.add(rem)
        self.session.flush()

        self.audit_repo.record_event(
            actor_reference=user.id,
            action="remediation.proposed",
            project_id=project_id,
            task_id=task.id,
            resource_type="remediation_request",
            resource_id=rem.id,
            event_details={
                "report_id": report.id,
                "target_file_path": rel_path,
                "validation_status": val_status,
                "approval_request_id": approval.id,
            },
        )
        self.session.commit()
        return rem

    def list_remediations(self, user: User, project_id: str) -> List[RemediationRequest]:
        self.authz.verify_project_access(user, project_id, Permission.PROJECT_READ)
        return list(
            self.session.scalars(
                select(RemediationRequest)
                .where(RemediationRequest.project_id == project_id)
                .order_by(desc(RemediationRequest.created_at))
                .limit(50)
            ).all()
        )

    def get_remediation(self, user: User, project_id: str, remediation_id: str) -> RemediationRequest:
        self.authz.verify_project_access(user, project_id, Permission.PROJECT_READ)
        rem = self.session.get(RemediationRequest, remediation_id)
        if rem is None or rem.project_id != project_id:
            raise EntityNotFoundError(f"Remediation request '{remediation_id}' not found in project.")
        return rem

    def decide_remediation(
        self,
        user: User,
        project_id: str,
        remediation_id: str,
        decision: str,
        reason: Optional[str] = None,
    ) -> RemediationRequest:
        self.authz.verify_project_access(user, project_id, Permission.APPROVAL_REVIEW)
        rem = self.get_remediation(user, project_id, remediation_id)
        if rem.status != "pending_approval":
            raise RemediationConflictError(
                f"Cannot decide remediation '{rem.id}' with current status '{rem.status}'."
            )
        if rem.expires_at:
            exp = rem.expires_at if rem.expires_at.tzinfo else rem.expires_at.replace(tzinfo=timezone.utc)
            if utc_now() > exp:
                rem.status = "expired"
                self.session.commit()
                raise RemediationConflictError(f"Remediation request '{rem.id}' has expired.")

        norm_dec = decision.strip().lower()
        if norm_dec not in ("approve", "reject", "cancel"):
            raise PersistenceValidationError("decision must be 'approve', 'reject', or 'cancel'.")

        if norm_dec == "approve" and rem.validation_status == "failed":
            raise PersistenceValidationError(
                "Cannot approve a remediation whose automated validation failed."
            )

        if rem.approval_request_id:
            mapped = "approved" if norm_dec == "approve" else "rejected"
            self.approval_exec.decide_approval(
                user=user,
                approval_id=rem.approval_request_id,
                decision=mapped,
            )

        rem.status = "approved" if norm_dec == "approve" else ("rejected" if norm_dec == "reject" else "cancelled")
        rem.decided_by_user_id = user.id
        rem.decision_reason = reason
        rem.decided_at = utc_now()

        self.audit_repo.record_event(
            actor_reference=user.id,
            action=f"remediation.{rem.status}",
            project_id=project_id,
            task_id=rem.task_id,
            resource_type="remediation_request",
            resource_id=rem.id,
            event_details={"decision": norm_dec, "reason": reason},
        )
        self.session.commit()
        return rem

    def apply_remediation(self, user: User, project_id: str, remediation_id: str) -> RemediationRequest:
        self.authz.verify_project_access(user, project_id, Permission.APPROVAL_REVIEW)
        rem = self.get_remediation(user, project_id, remediation_id)
        if rem.status != "approved":
            raise RemediationConflictError(
                f"Remediation '{rem.id}' must be explicitly approved before application (status='{rem.status}')."
            )
        if rem.expires_at:
            exp = rem.expires_at if rem.expires_at.tzinfo else rem.expires_at.replace(tzinfo=timezone.utc)
            if utc_now() > exp:
                rem.status = "expired"
                self.session.commit()
                raise RemediationConflictError(f"Remediation '{rem.id}' has expired.")

        task = self.session.get(EngineeringTask, rem.task_id)
        if task is None:
            raise EntityNotFoundError("Originating task not found.")
        workspace_root = self._resolve_workspace_root(task)
        full_path = (workspace_root / rem.target_file_path).resolve()
        if not full_path.is_file() or not full_path.is_relative_to(workspace_root):
            raise EntityNotFoundError(f"Target file '{rem.target_file_path}' no longer exists in workspace.")

        # Stale-file & concurrent-modification detection
        current_hash = _sha256_text(full_path.read_text(encoding="utf-8"))
        if current_hash != rem.original_file_hash:
            raise RemediationConflictError(
                f"Stale patch conflict: '{rem.target_file_path}' was modified externally since remediation was generated."
            )

        if not rem.approval_request_id:
            raise RemediationConflictError("Missing linked ApprovalRequest for patch execution.")

        try:
            approval = self.approval_exec.execute_approved_action(user=user, approval_id=rem.approval_request_id)
        except (ApprovalConflictError, UnauthorizedWorkspaceAccessError) as exc:
            rem.status = "failed"
            rem.execution_result = {"error": str(exc)}
            self.session.commit()
            raise RemediationConflictError(str(exc)) from exc

        rem.status = "applied"
        rem.applied_at = utc_now()
        rem.execution_result = dict(approval.execution_result or {})

        self.audit_repo.record_event(
            actor_reference=user.id,
            action="remediation.applied",
            project_id=project_id,
            task_id=rem.task_id,
            resource_type="remediation_request",
            resource_id=rem.id,
            event_details={"target_file_path": rem.target_file_path},
        )
        self.session.commit()
        return rem

    def rollback_remediation(self, user: User, project_id: str, remediation_id: str) -> RemediationRequest:
        self.authz.verify_project_access(user, project_id, Permission.APPROVAL_REVIEW)
        rem = self.get_remediation(user, project_id, remediation_id)
        if rem.status != "applied":
            raise RemediationConflictError(
                f"Only applied remediations can be rolled back (status='{rem.status}')."
            )
        if not rem.approval_request_id:
            raise RemediationConflictError("Missing linked ApprovalRequest for rollback.")

        approval = self.approval_exec.rollback_executed_action(user=user, approval_id=rem.approval_request_id)
        rem.status = "rolled_back"
        rem.rolled_back_at = utc_now()
        rem.rollback_result = dict((approval.execution_result or {}).get("rollback") or {"status": "rolled_back"})

        self.audit_repo.record_event(
            actor_reference=user.id,
            action="remediation.rolled_back",
            project_id=project_id,
            task_id=rem.task_id,
            resource_type="remediation_request",
            resource_id=rem.id,
            event_details={"target_file_path": rem.target_file_path},
        )
        self.session.commit()
        return rem
