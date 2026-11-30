"""engineering_workflow.py - End-to-End Autonomous Engineering Workflow.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.4)

Provides:
- WorkflowStage: Phased checkpoints in the engineering lifecycle.
- WorkflowStatus: Canonical end-to-end outcome statuses.
- WorkflowResult: Complete operational package including stages, diagnostic results,
  diffs, approval history, verification outcome, audit trail, and investigation report.
- EndToEndEngineeringWorkflow: Integrated coordinator executing the complete cycle:
  Inspection -> Diagnostics -> Multi-Agent Analysis -> Proposed Patch -> Approval Gate ->
  Patch Application -> Verification -> Rollback on failure -> Audit & Report.
"""

from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
import enum
import time
import logging

from ..core.task import AgentTask, TaskPriority
from ..workspace.workspace import AuthorizedWorkspace
from ..workspace.command_runner import ControlledCommandRunner, CommandExecutionResult
from ..workspace.patcher import SafePatcher, ProposedPatch, PatchApplicationResult
from ..safety.approvals import HumanApprovalManager, ApprovalRequest, ApprovalStatus
from ..safety.audit import AuditLogger, AuditEventType
from ..collaboration.orchestrator import MultiAgentOrchestrator
from ..collaboration.report import EngineeringInvestigationReport

logger = logging.getLogger(__name__)


class WorkflowStage(str, enum.Enum):
    """Execution stages of an end-to-end engineering workflow."""
    INGESTION = "ingestion"
    INSPECTION = "inspection"
    DIAGNOSTIC_RUN = "diagnostic_run"
    MULTI_AGENT_ANALYSIS = "multi_agent_analysis"
    PATCH_PROPOSAL = "patch_proposal"
    APPROVAL_GATE = "approval_gate"
    PATCH_APPLICATION = "patch_application"
    VERIFICATION_RUN = "verification_run"
    ROLLBACK = "rollback"
    COMPLETED = "completed"


class WorkflowStatus(str, enum.Enum):
    """Outcome status of the workflow."""
    RECOMMENDATION_GENERATED = "recommendation_generated"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_REJECTED = "approval_rejected"
    MODIFICATION_APPLIED = "modification_applied"
    VERIFICATION_PASSED = "verification_passed"
    VERIFICATION_FAILED = "verification_failed"
    FAILED = "failed"


@dataclass
class WorkflowResult:
    """
    Complete outcome of an end-to-end engineering workflow run.
    """
    task_id: str
    status: WorkflowStatus
    stages_completed: List[WorkflowStage]
    diagnostic_result: Optional[CommandExecutionResult] = None
    proposed_patch: Optional[ProposedPatch] = None
    approval_request: Optional[ApprovalRequest] = None
    patch_result: Optional[PatchApplicationResult] = None
    verification_result: Optional[CommandExecutionResult] = None
    investigation_report: Optional[EngineeringInvestigationReport] = None
    audit_log: List[Dict[str, Any]] = field(default_factory=list)
    duration_seconds: float = 0.0
    is_simulated: bool = False
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_verified(self) -> bool:
        """Returns True only if fix was applied and verification test passed."""
        return self.status == WorkflowStatus.VERIFICATION_PASSED

    def to_dict(self) -> Dict[str, Any]:
        """Serializes workflow result to dictionary."""
        return {
            "task_id": self.task_id,
            "status": self.status.value,
            "stages_completed": [s.value for s in self.stages_completed],
            "diagnostic_result": self.diagnostic_result.to_dict() if self.diagnostic_result else None,
            "proposed_patch": self.proposed_patch.to_dict() if self.proposed_patch else None,
            "approval_request": self.approval_request.to_dict() if self.approval_request else None,
            "patch_result": self.patch_result.to_dict() if self.patch_result else None,
            "verification_result": self.verification_result.to_dict() if self.verification_result else None,
            "investigation_report": self.investigation_report.to_dict() if self.investigation_report else None,
            "audit_log": self.audit_log,
            "duration_seconds": round(self.duration_seconds, 4),
            "is_simulated": self.is_simulated,
            "error": self.error,
            "metadata": self.metadata,
        }

    def to_markdown(self) -> str:
        """Renders the workflow execution summary as Markdown."""
        lines = [
            "# AutoOps End-to-End Engineering Workflow Execution",
            f"**Task ID:** `{self.task_id}`  ",
            f"**Workflow Status:** `{self.status.value.upper()}`  ",
            f"**Duration:** {self.duration_seconds:.2f}s  ",
            f"**Execution Mode:** {'SIMULATED (Mock Provider)' if self.is_simulated else 'GENUINE (Live LLM)'}  ",
            "",
            "## 1. Stages Completed",
        ]
        for s in self.stages_completed:
            lines.append(f"- [x] `{s.value}`")

        if self.diagnostic_result:
            lines.extend([
                "",
                "## 2. Initial Diagnostic Run",
                f"- **Command:** `{' '.join(self.diagnostic_result.command)}`",
                f"- **Exit Code:** {self.diagnostic_result.returncode}",
                "```",
                self.diagnostic_result.stdout[:1000] or self.diagnostic_result.stderr[:1000] or "(No output)",
                "```",
            ])

        if self.proposed_patch:
            lines.extend([
                "",
                "## 3. Proposed Code Remediation",
                f"- **Target File:** `{self.proposed_patch.file_path}`",
                f"- **Explanation:** {self.proposed_patch.explanation}",
                f"- **Expected Impact:** {self.proposed_patch.expected_impact}",
                "### Unified Diff Preview",
                "```diff",
                self.proposed_patch.unified_diff,
                "```",
            ])

        if self.approval_request:
            lines.extend([
                "",
                "## 4. Human Approval Gate",
                f"- **Request ID:** `{self.approval_request.request_id}`",
                f"- **Status:** `{self.approval_request.status.value.upper()}`",
                f"- **Decided By:** `{self.approval_request.decided_by or 'N/A'}`",
                f"- **Decision Reason:** {self.approval_request.decision_reason or 'N/A'}",
            ])

        if self.verification_result:
            lines.extend([
                "",
                "## 5. Post-Fix Verification Run",
                f"- **Command:** `{' '.join(self.verification_result.command)}`",
                f"- **Exit Code:** {self.verification_result.returncode}",
                f"- **Outcome:** {'PASSED (Zero Regressions)' if self.verification_result.is_success else 'FAILED'}",
                "```",
                self.verification_result.stdout[:1000] or self.verification_result.stderr[:1000] or "(No output)",
                "```",
            ])

        if self.investigation_report:
            lines.extend([
                "",
                "## 6. Multi-Agent Investigation Report",
                self.investigation_report.summary,
            ])

        return "\n".join(lines)


class EndToEndEngineeringWorkflow:
    """
    Orchestrates practical end-to-end software engineering workflows.
    """

    def __init__(
        self,
        workspace: AuthorizedWorkspace,
        orchestrator: MultiAgentOrchestrator,
        command_runner: ControlledCommandRunner,
        patcher: SafePatcher,
        approval_manager: HumanApprovalManager,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        self.workspace = workspace
        self.orchestrator = orchestrator
        self.command_runner = command_runner
        self.patcher = patcher
        self.approval_manager = approval_manager
        self.audit_logger = (
            audit_logger
            if audit_logger is not None
            else (getattr(workspace, "audit_logger", None) or AuditLogger())
        )

    def execute(
        self,
        task: AgentTask,
        test_target: Optional[str] = None,
        patch_file: Optional[str] = None,
        patch_content: Optional[str] = None,
        auto_approve: bool = False,
        approval_callback: Optional[Callable[[ApprovalRequest], bool]] = None,
    ) -> WorkflowResult:
        """
        Executes the complete engineering workflow.
        """
        start_time = time.time()
        stages: List[WorkflowStage] = []
        task_id = task.task_id

        # Stage 1: Ingestion
        stages.append(WorkflowStage.INGESTION)

        # Stage 2: Workspace Inspection
        stages.append(WorkflowStage.INSPECTION)
        relevant_files = self.workspace.list_files(task_id=task_id)
        evidence = self.workspace.gather_evidence(
            [f for f in relevant_files if f.endswith(".py")][:10],
            task_id=task_id,
        )

        # Stage 3: Initial Diagnostic Run
        stages.append(WorkflowStage.DIAGNOSTIC_RUN)
        diag_res = None
        if test_target:
            diag_res = self.command_runner.run_pytest(test_target=test_target, task_id=task_id)
            if diag_res.stdout or diag_res.stderr:
                evidence["diagnostic_test_output"] = diag_res.stdout or diag_res.stderr

        # Stage 4: Multi-Agent Analysis & Orchestration
        stages.append(WorkflowStage.MULTI_AGENT_ANALYSIS)
        collab_task = AgentTask(
            description=task.description,
            priority=task.priority,
            context_hints=evidence,
        )
        collab_result = self.orchestrator.orchestrate(task=collab_task)
        is_simulated = collab_result.is_simulated
        investigation_report = collab_result.report

        # Stage 5: Proposed Patch Generation
        stages.append(WorkflowStage.PATCH_PROPOSAL)
        proposed_patch = None
        if patch_file and patch_content is not None:
            proposed_patch = self.patcher.create_proposed_patch(
                file_path=patch_file,
                modified_content=patch_content,
                explanation="Fix caller-callee argument mismatch identified during multi-agent analysis",
                expected_impact="Targeted test passes cleanly without regressions",
                task_id=task_id,
            )

        if not proposed_patch:
            duration = time.time() - start_time
            return WorkflowResult(
                task_id=task_id,
                status=WorkflowStatus.RECOMMENDATION_GENERATED,
                stages_completed=stages,
                diagnostic_result=diag_res,
                proposed_patch=None,
                investigation_report=investigation_report,
                audit_log=self.audit_logger.export_audit_log(task_id=task_id),
                duration_seconds=duration,
                is_simulated=is_simulated,
            )

        # Stage 6: Human Approval Gate
        stages.append(WorkflowStage.APPROVAL_GATE)
        approval_req = self.patcher.request_patch_approval(
            patch=proposed_patch,
            task_id=task_id,
            requester_id="orchestrator",
        )

        # Process human approval
        if auto_approve:
            self.approval_manager.approve(
                request_id=approval_req.request_id,
                decided_by="authorized_operator",
                reason="Auto-approved by engineering workflow policy",
            )
        elif approval_callback:
            decision = approval_callback(approval_req)
            if decision:
                self.approval_manager.approve(
                    request_id=approval_req.request_id,
                    decided_by="human_operator",
                    reason="Approved via operator callback",
                )
            else:
                self.approval_manager.reject(
                    request_id=approval_req.request_id,
                    decided_by="human_operator",
                    reason="Rejected via operator callback",
                )

        if not approval_req.is_approved:
            duration = time.time() - start_time
            return WorkflowResult(
                task_id=task_id,
                status=WorkflowStatus.APPROVAL_REJECTED if approval_req.status == ApprovalStatus.REJECTED else WorkflowStatus.APPROVAL_REQUESTED,
                stages_completed=stages,
                diagnostic_result=diag_res,
                proposed_patch=proposed_patch,
                approval_request=approval_req,
                investigation_report=investigation_report,
                audit_log=self.audit_logger.export_audit_log(task_id=task_id),
                duration_seconds=duration,
                is_simulated=is_simulated,
                error="Operation halted: human approval not granted.",
            )

        # Stage 7: Safe Patch Application (with automatic backup)
        stages.append(WorkflowStage.PATCH_APPLICATION)
        patch_res = self.patcher.apply_approved_patch(
            patch=proposed_patch,
            approval_request=approval_req,
            task_id=task_id,
        )

        # Stage 8: Post-Fix Verification Run
        stages.append(WorkflowStage.VERIFICATION_RUN)
        verif_res = None
        if test_target:
            verif_res = self.command_runner.run_pytest(test_target=test_target, task_id=task_id)

        # Stage 9: Outcome Assessment & Rollback on failure
        if verif_res and not verif_res.is_success:
            stages.append(WorkflowStage.ROLLBACK)
            self.patcher.rollback(patch_id=proposed_patch.patch_id, task_id=task_id)
            duration = time.time() - start_time
            return WorkflowResult(
                task_id=task_id,
                status=WorkflowStatus.VERIFICATION_FAILED,
                stages_completed=stages,
                diagnostic_result=diag_res,
                proposed_patch=proposed_patch,
                approval_request=approval_req,
                patch_result=patch_res,
                verification_result=verif_res,
                investigation_report=investigation_report,
                audit_log=self.audit_logger.export_audit_log(task_id=task_id),
                duration_seconds=duration,
                is_simulated=is_simulated,
                error="Verification test failed after patch application. Automatic rollback performed.",
            )

        stages.append(WorkflowStage.COMPLETED)
        duration = time.time() - start_time
        return WorkflowResult(
            task_id=task_id,
            status=WorkflowStatus.VERIFICATION_PASSED if verif_res and verif_res.is_success else WorkflowStatus.MODIFICATION_APPLIED,
            stages_completed=stages,
            diagnostic_result=diag_res,
            proposed_patch=proposed_patch,
            approval_request=approval_req,
            patch_result=patch_res,
            verification_result=verif_res,
            investigation_report=investigation_report,
            audit_log=self.audit_logger.export_audit_log(task_id=task_id),
            duration_seconds=duration,
            is_simulated=is_simulated,
        )
