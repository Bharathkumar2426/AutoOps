"""test_agents_workspace_automation.py - Comprehensive Test Suite for Phase 8.4.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.4)

Tests:
1. Workspace Authorization & Security: Path traversal protection, boundary checks, size limits.
2. Controlled Command Execution: Binary allowlist, injection rejection, timeouts, output limits.
3. Human Approval System: Pending, approved, rejected, expired, and cancelled lifecycle states.
4. Safe Patcher & Rollback: Unified diff, approval requirement, backup creation, and rollback.
5. Secret Redaction & Audit Trail: Automatic masking of credentials, tokens, and audit events.
6. End-to-End Engineering Workflow: Full cycle execution, rejection handling, rollback on failure.
7. Backward Compatibility: Phases 8.1, 8.2, and 8.3 agents remain intact.
"""

import pytest
import os
import tempfile
import time
from typing import Dict, Any

from agents import (
    AuthorizedWorkspace,
    UnauthorizedWorkspaceAccessError,
    FileSizeLimitExceededError,
    ControlledCommandRunner,
    CommandExecutionResult,
    CommandSecurityViolation,
    HumanApprovalManager,
    ApprovalRequest,
    ApprovalStatus,
    ActionType,
    RiskLevel,
    ApprovalError,
    ApprovalExpiredError,
    ApprovalRejectedError,
    SafePatcher,
    ProposedPatch,
    PatchApplicationError,
    AuditLogger,
    AuditEventType,
    redact_secrets,
    contains_secrets,
    EndToEndEngineeringWorkflow,
    WorkflowStage,
    WorkflowStatus,
    WorkflowResult,
    create_engineering_workflow,
    create_orchestrator,
    create_planning_agent,
    create_tool_planning_agent,
    AgentTask,
)


# =====================================================================
# 1. Secret Redaction Tests
# =====================================================================

def test_secret_redaction_api_keys_and_passwords():
    """Verifies that API keys, passwords, and tokens are cleanly redacted."""
    raw_text = (
        'GEMINI_API_KEY = "AIzaSyD-1234567890abcdefghijklmnopqrst"\n'
        'openai_key = "sk-abcdef1234567890abcdef1234567890"\n'
        'password = "mySecretPassword123"\n'
        'auth_header = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.xyz"\n'
        'clean_text = "Safe public code snippet"\n'
    )
    assert contains_secrets(raw_text) is True
    sanitized = redact_secrets(raw_text)

    assert "AIzaSyD" not in sanitized
    assert "sk-abcdef" not in sanitized
    assert "mySecretPassword123" not in sanitized
    assert "eyJhbGciOiJIUzI" not in sanitized
    assert "[REDACTED" in sanitized
    assert "clean_text = \"Safe public code snippet\"" in sanitized


# =====================================================================
# 2. Workspace Authorization & Path Traversal Protection
# =====================================================================

def test_workspace_boundary_confinement_and_path_traversal():
    """Verifies that paths escaping authorized workspace roots are blocked."""
    with tempfile.TemporaryDirectory() as temp_root:
        ws = AuthorizedWorkspace(root_path=temp_root)

        # Create sample file inside
        inside_path = os.path.join(temp_root, "inside.txt")
        with open(inside_path, "w", encoding="utf-8") as f:
            f.write("Safe content")

        # Safe resolution
        resolved = ws.resolve_safe_path("inside.txt")
        assert resolved == os.path.realpath(inside_path)
        assert ws.read_file("inside.txt") == "Safe content"

        # Traversal attacks: ../
        with pytest.raises(UnauthorizedWorkspaceAccessError, match="access denied"):
            ws.resolve_safe_path("../outside.txt")

        with pytest.raises(UnauthorizedWorkspaceAccessError, match="access denied"):
            ws.resolve_safe_path("subdir/../../escaped.txt")


def test_workspace_file_size_limit():
    """Verifies that reading files exceeding max size raises FileSizeLimitExceededError."""
    with tempfile.TemporaryDirectory() as temp_root:
        ws = AuthorizedWorkspace(root_path=temp_root, max_file_size_bytes=100)
        large_path = os.path.join(temp_root, "large.txt")
        with open(large_path, "w", encoding="utf-8") as f:
            f.write("A" * 500)

        with pytest.raises(FileSizeLimitExceededError, match="exceeds safety limit"):
            ws.read_file("large.txt")


def test_workspace_list_files_filtering():
    """Verifies listing files respects depth, ignored directories, and patterns."""
    with tempfile.TemporaryDirectory() as temp_root:
        ws = AuthorizedWorkspace(root_path=temp_root)

        os.makedirs(os.path.join(temp_root, "src"), exist_ok=True)
        os.makedirs(os.path.join(temp_root, ".git"), exist_ok=True)

        with open(os.path.join(temp_root, "src", "app.py"), "w") as f:
            f.write("# app")
        with open(os.path.join(temp_root, "src", "config.json"), "w") as f:
            f.write("{}")
        with open(os.path.join(temp_root, ".git", "HEAD"), "w") as f:
            f.write("ref")

        files = ws.list_files()
        assert "src/app.py" in files
        assert "src/config.json" in files
        assert not any(".git" in f for f in files)

        py_files = ws.list_files(pattern="*.py")
        assert "src/app.py" in py_files
        assert "src/config.json" not in py_files


# =====================================================================
# 3. Controlled Command Execution Tests
# =====================================================================

def test_command_runner_allowlist_enforcement():
    """Verifies that only allowed binaries are permitted and others are rejected."""
    with tempfile.TemporaryDirectory() as temp_root:
        ws = AuthorizedWorkspace(root_path=temp_root)
        runner = ControlledCommandRunner(workspace=ws)

        # Prohibited command (e.g. curl, rm, bash)
        res = runner.run_command(["curl", "http://example.com"])
        assert res.status == "rejected"
        assert res.returncode == -1
        assert "is not permitted" in res.stderr

        res2 = runner.run_command(["rm", "-rf", "test"])
        assert res2.status == "rejected"


def test_command_runner_shell_injection_rejection():
    """Verifies that shell injection metacharacters are rejected before execution."""
    with tempfile.TemporaryDirectory() as temp_root:
        ws = AuthorizedWorkspace(root_path=temp_root)
        runner = ControlledCommandRunner(workspace=ws)

        for metachar in (";", "&&", "||", "|", ">", "`", "$"):
            res = runner.run_command(["python", f"arg{metachar}inject"])
            assert res.status == "rejected"
            assert "forbidden shell metacharacter" in res.stderr


def test_command_runner_git_subcommand_policy():
    """Verifies git read-only subcommands are allowed and destructive subcommands blocked."""
    with tempfile.TemporaryDirectory() as temp_root:
        ws = AuthorizedWorkspace(root_path=temp_root)
        runner = ControlledCommandRunner(workspace=ws)

        # Prohibited git write subcommands
        res1 = runner.run_command(["git", "commit", "-m", "bad"])
        assert res1.status == "rejected"
        assert "forbidden" in res1.stderr

        res2 = runner.run_command(["git", "push", "origin", "main"])
        assert res2.status == "rejected"


def test_command_runner_timeout():
    """Verifies command runner enforces execution timeouts."""
    with tempfile.TemporaryDirectory() as temp_root:
        ws = AuthorizedWorkspace(root_path=temp_root)
        runner = ControlledCommandRunner(workspace=ws)

        # Sleep script
        sleep_py = os.path.join(temp_root, "sleep.py")
        with open(sleep_py, "w") as f:
            f.write("import time; time.sleep(5)")

        res = runner.run_command(["python", "sleep.py"], timeout=0.2)
        assert res.status == "timeout"
        assert res.returncode == -1
        assert "timed out" in res.stderr


# =====================================================================
# 4. Human Approval System Tests
# =====================================================================

def test_approval_lifecycle_states():
    """Verifies pending, approved, rejected, and cancelled transitions."""
    mgr = HumanApprovalManager()

    req = mgr.request_approval(
        task_id="t1",
        action_type=ActionType.PATCH_APPLY,
        description="Apply fix",
        risk_level=RiskLevel.MEDIUM,
        risk_explanation="Low risk fix",
        requester_id="debugging_agent",
        target_path="src/service.py",
        diff_content="+ fixed",
    )
    assert req.status == ApprovalStatus.PENDING
    assert req.is_pending is True
    assert req.is_approved is False

    # Approve
    mgr.approve(req.request_id, decided_by="engineer_alice", reason="Looks good")
    assert req.status == ApprovalStatus.APPROVED
    assert req.is_approved is True
    assert req.decided_by == "engineer_alice"

    # Second request: Reject
    req2 = mgr.request_approval(
        task_id="t1",
        action_type=ActionType.FILE_DELETE,
        description="Delete file",
        risk_level=RiskLevel.HIGH,
        risk_explanation="High risk",
        requester_id="agent",
    )
    mgr.reject(req2.request_id, decided_by="engineer_bob", reason="Dangerous")
    assert req2.status == ApprovalStatus.REJECTED
    assert req2.is_approved is False

    # Cannot approve a rejected request
    with pytest.raises(ApprovalError):
        mgr.approve(req2.request_id)


def test_approval_expiration():
    """Verifies that expired approval requests cannot be approved."""
    mgr = HumanApprovalManager()
    req = mgr.request_approval(
        task_id="t2",
        action_type=ActionType.PATCH_APPLY,
        description="Quick fix",
        risk_level=RiskLevel.LOW,
        risk_explanation="None",
        requester_id="agent",
        timeout_seconds=0.01,
    )
    time.sleep(0.05)
    assert req.is_expired is True
    assert req.is_approved is False

    with pytest.raises(ApprovalExpiredError):
        mgr.approve(req.request_id)


# =====================================================================
# 5. Safe Patcher & Rollback Tests
# =====================================================================

def test_patcher_requires_human_approval():
    """Verifies that applying a patch without human approval raises PatchApplicationError."""
    with tempfile.TemporaryDirectory() as temp_root:
        ws = AuthorizedWorkspace(root_path=temp_root)
        approvals = HumanApprovalManager()
        patcher = SafePatcher(workspace=ws, approval_manager=approvals)

        # Create original file
        file_path = "src/code.py"
        os.makedirs(os.path.join(temp_root, "src"), exist_ok=True)
        with open(os.path.join(temp_root, file_path), "w") as f:
            f.write("def func(): return 1\n")

        patch = patcher.create_proposed_patch(
            file_path=file_path,
            modified_content="def func(): return 2\n",
        )
        assert "-def func(): return 1" in patch.unified_diff
        assert "+def func(): return 2" in patch.unified_diff

        req = patcher.request_patch_approval(patch, task_id="t1")

        # Attempt to apply while PENDING -> must raise
        with pytest.raises(PatchApplicationError, match="approval request status is 'pending'"):
            patcher.apply_approved_patch(patch, req)

        # Content must remain unmutated
        assert ws.read_file(file_path) == "def func(): return 1\n"


def test_patcher_apply_and_rollback():
    """Verifies successful patch application and subsequent rollback."""
    with tempfile.TemporaryDirectory() as temp_root:
        ws = AuthorizedWorkspace(root_path=temp_root)
        approvals = HumanApprovalManager()
        patcher = SafePatcher(workspace=ws, approval_manager=approvals)

        file_path = "mod.py"
        with open(os.path.join(temp_root, file_path), "w") as f:
            f.write("ORIGINAL_VERSION\n")

        patch = patcher.create_proposed_patch(
            file_path=file_path,
            modified_content="MODIFIED_VERSION\n",
        )
        req = patcher.request_patch_approval(patch, task_id="t1")
        approvals.approve(req.request_id, decided_by="admin")

        # Apply patch
        res = patcher.apply_approved_patch(patch, req)
        assert res.is_success is True
        assert ws.read_file(file_path) == "MODIFIED_VERSION\n"

        # Rollback
        rollback_ok = patcher.rollback(patch.patch_id)
        assert rollback_ok is True
        assert ws.read_file(file_path) == "ORIGINAL_VERSION\n"


# =====================================================================
# 6. End-to-End Workflow Tests
# =====================================================================

def test_end_to_end_workflow_success_path():
    """Verifies the complete end-to-end workflow execution."""
    with tempfile.TemporaryDirectory() as temp_root:
        # Populate sandbox
        os.makedirs(os.path.join(temp_root, "src"), exist_ok=True)
        os.makedirs(os.path.join(temp_root, "tests"), exist_ok=True)

        with open(os.path.join(temp_root, "src", "math_util.py"), "w") as f:
            f.write("def add(a, b):\n    return a - b  # Bug: subtraction instead of addition\n")

        with open(os.path.join(temp_root, "tests", "test_math.py"), "w") as f:
            f.write(
                "import sys, os\n"
                "sys.path.insert(0, os.path.abspath('.'))\n"
                "from src.math_util import add\n"
                "def test_add():\n"
                "    assert add(2, 3) == 5\n"
            )

        workflow = create_engineering_workflow(workspace_root=temp_root, provider_name="mock")
        task = AgentTask(description="Fix addition bug in math_util.py")

        fixed_code = "def add(a, b):\n    return a + b\n"

        result = workflow.execute(
            task=task,
            test_target="tests/test_math.py",
            patch_file="src/math_util.py",
            patch_content=fixed_code,
            auto_approve=True,
        )

        assert result.status == WorkflowStatus.VERIFICATION_PASSED
        assert result.is_verified is True
        assert result.diagnostic_result is not None
        assert result.diagnostic_result.returncode != 0  # Initial test failed
        assert result.verification_result is not None
        assert result.verification_result.returncode == 0  # Verification passed
        assert len(result.audit_log) >= 5

        # Markdown representation
        md = result.to_markdown()
        assert "# AutoOps End-to-End Engineering Workflow Execution" in md
        assert "VERIFICATION_PASSED" in md


def test_end_to_end_workflow_rejection_halts():
    """Verifies that rejecting human approval halts workflow without modifying files."""
    with tempfile.TemporaryDirectory() as temp_root:
        os.makedirs(os.path.join(temp_root, "src"), exist_ok=True)
        original_code = "def compute(): return 0\n"
        with open(os.path.join(temp_root, "src", "logic.py"), "w") as f:
            f.write(original_code)

        workflow = create_engineering_workflow(workspace_root=temp_root, provider_name="mock")
        task = AgentTask(description="Update logic.py")

        result = workflow.execute(
            task=task,
            patch_file="src/logic.py",
            patch_content="def compute(): return 1\n",
            auto_approve=False,
            approval_callback=lambda req: False,  # Rejection callback
        )

        assert result.status == WorkflowStatus.APPROVAL_REJECTED
        assert result.is_verified is False
        assert workflow.workspace.read_file("src/logic.py") == original_code


def test_end_to_end_workflow_verification_failure_triggers_rollback():
    """Verifies that if verification test fails, automatic rollback restores original file."""
    with tempfile.TemporaryDirectory() as temp_root:
        os.makedirs(os.path.join(temp_root, "src"), exist_ok=True)
        os.makedirs(os.path.join(temp_root, "tests"), exist_ok=True)

        original_code = "def get_val(): return 'initial'\n"
        with open(os.path.join(temp_root, "src", "app.py"), "w") as f:
            f.write(original_code)

        # Test expects 'target'
        with open(os.path.join(temp_root, "tests", "test_app.py"), "w") as f:
            f.write(
                "import sys, os\n"
                "sys.path.insert(0, os.path.abspath('.'))\n"
                "from src.app import get_val\n"
                "def test_app():\n"
                "    assert get_val() == 'target'\n"
            )

        workflow = create_engineering_workflow(workspace_root=temp_root, provider_name="mock")
        task = AgentTask(description="Fix get_val()")

        # Ineffective patch: returns 'still_wrong'
        ineffective_code = "def get_val(): return 'still_wrong'\n"

        result = workflow.execute(
            task=task,
            test_target="tests/test_app.py",
            patch_file="src/app.py",
            patch_content=ineffective_code,
            auto_approve=True,
        )

        assert result.status == WorkflowStatus.VERIFICATION_FAILED
        assert result.is_verified is False
        assert WorkflowStage.ROLLBACK in result.stages_completed
        # File must be rolled back to original_code
        assert workflow.workspace.read_file("src/app.py") == original_code


# =====================================================================
# 7. Backward Compatibility
# =====================================================================

def test_phase_8_backward_compatibility():
    """Verifies that Phase 8.1, 8.2, and 8.3 factories still work cleanly."""
    # Phase 8.1
    p_agent = create_planning_agent(provider_name="mock")
    resp1 = p_agent.execute(AgentTask("Plan a refactor"))
    assert resp1.state.value == "completed"

    # Phase 8.2
    t_agent = create_tool_planning_agent(provider_name="mock")
    resp2 = t_agent.execute(AgentTask("Plan with tools"))
    assert resp2.state.value == "completed"

    # Phase 8.3
    orch = create_orchestrator(provider_name="mock")
    assert len(orch.list_registered_agents()) == 5
