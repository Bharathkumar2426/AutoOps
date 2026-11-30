"""agent_workspace_workflow_demo.py - Practical End-to-End Engineering Workflow Demo.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.4)

Demonstrates:
1. Setup of an isolated, safe sandbox workspace (zero risk to AutoOps repository).
2. Natural-language engineering task ingestion.
3. Workspace inspection and evidence collection.
4. Initial diagnostic test execution reproducing the failure.
5. Multi-agent investigation isolating the caller-callee argument mismatch.
6. Reviewable proposed code patch generation with unified diff.
7. Explicit human approval gating (prompting user or automated confirmation).
8. Safe patch application with automatic recoverable backup.
9. Post-fix verification test run confirming the fix.
10. Final Engineering Investigation Report and complete security audit trail.

Usage:
  # Offline deterministic mock demonstration (default):
  py -3.12 agents/examples/agent_workspace_workflow_demo.py

  # Interactive human approval prompt:
  py -3.12 agents/examples/agent_workspace_workflow_demo.py --interactive

  # Live Google Gemini demonstration (reads GEMINI_API_KEY from environment):
  py -3.12 agents/examples/agent_workspace_workflow_demo.py --provider gemini

  # Output as structured JSON:
  py -3.12 agents/examples/agent_workspace_workflow_demo.py --json
"""

import sys
import os
import argparse
import tempfile
import json
from typing import Optional

# Ensure workspace root is in sys.path
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from agents import (
    create_engineering_workflow,
    AgentTask,
    TaskPriority,
    WorkflowResult,
    ApprovalRequest,
)


def populate_sandbox_workspace(sandbox_dir: str) -> None:
    """Populates an isolated test repository containing a realistic failing test."""
    src_dir = os.path.join(sandbox_dir, "src")
    tests_dir = os.path.join(sandbox_dir, "tests")
    os.makedirs(src_dir, exist_ok=True)
    os.makedirs(tests_dir, exist_ok=True)

    # Initial buggy service file
    service_code = (
        "# src/service.py - Production Service Dispatcher\n"
        "from typing import Dict, Any, Optional\n"
        "\n"
        "class ServiceDispatcher:\n"
        "    \"\"\"Dispatches incoming engineering requests with execution bounds.\"\"\"\n"
        "    def execute_request(self, payload: Dict[str, Any], timeout: int = 30) -> Dict[str, Any]:\n"
        "        if not isinstance(payload, dict):\n"
        "            raise TypeError(\"Payload must be a dictionary.\")\n"
        "        return {\"status\": \"ok\", \"processed\": True, \"timeout\": timeout}\n"
    )
    with open(os.path.join(src_dir, "service.py"), "w", encoding="utf-8") as f:
        f.write(service_code)

    # Test file that calls the service with keyword argument mismatch
    test_code = (
        "# tests/test_service.py - Service Test Suite\n"
        "import sys\n"
        "import os\n"
        "sys.path.insert(0, os.path.abspath('.'))\n"
        "from src.service import ServiceDispatcher\n"
        "\n"
        "def test_service_execution():\n"
        "    dispatcher = ServiceDispatcher()\n"
        "    # Line 9: Caller passes 'timeout_seconds' instead of 'timeout'\n"
        "    response = dispatcher.execute_request(payload={\"action\": \"health_check\"}, timeout_seconds=15)\n"
        "    assert response[\"status\"] == \"ok\"\n"
        "    assert response[\"processed\"] is True\n"
    )
    with open(os.path.join(tests_dir, "test_service.py"), "w", encoding="utf-8") as f:
        f.write(test_code)


def get_fixed_service_code() -> str:
    """Returns the targeted fix accommodating timeout_seconds with backwards compatibility."""
    return (
        "# src/service.py - Production Service Dispatcher\n"
        "from typing import Dict, Any, Optional\n"
        "\n"
        "class ServiceDispatcher:\n"
        "    \"\"\"Dispatches incoming engineering requests with execution bounds.\"\"\"\n"
        "    def execute_request(self, payload: Dict[str, Any], timeout: int = 30, **kwargs: Any) -> Dict[str, Any]:\n"
        "        if not isinstance(payload, dict):\n"
        "            raise TypeError(\"Payload must be a dictionary.\")\n"
        "        effective_timeout = kwargs.get(\"timeout_seconds\", timeout)\n"
        "        return {\"status\": \"ok\", \"processed\": True, \"timeout\": effective_timeout}\n"
    )


def run_demo(
    provider: str = "mock",
    model: Optional[str] = None,
    interactive: bool = False,
    output_json: bool = False,
) -> int:
    """Runs the AutoOps Phase 8.4 practical end-to-end engineering workflow demo."""
    with tempfile.TemporaryDirectory(prefix="autoops_demo_") as sandbox_dir:
        populate_sandbox_workspace(sandbox_dir)

        # Initialize workflow bound strictly to sandbox workspace
        workflow = create_engineering_workflow(
            workspace_root=sandbox_dir,
            provider_name=provider,
            model_name=model,
        )

        task = AgentTask(
            description=(
                "Diagnose test failure in tests/test_service.py, inspect caller-callee boundaries "
                "in src/service.py, generate a backwards-compatible fix, request human approval, "
                "apply the patch, and verify with pytest."
            ),
            priority=TaskPriority.HIGH,
        )

        def interactive_approval_callback(req: ApprovalRequest) -> bool:
            if not interactive:
                return True
            print("\n" + "=" * 80)
            print(" [HUMAN APPROVAL GATE - OPERATOR REVIEW REQUIRED]")
            print("=" * 80)
            print(f"Request ID:    {req.request_id}")
            print(f"Target File:   {req.target_path}")
            print(f"Risk Level:    {req.risk_level.value.upper()}")
            print(f"Explanation:   {req.risk_explanation}")
            print("\n--- Proposed Unified Diff ---")
            print(req.diff_content or "(No diff)")
            print("-----------------------------")
            choice = input("\nDo you authorize applying this patch? [y/N]: ").strip().lower()
            return choice in ("y", "yes")

        if not output_json:
            print("=" * 80)
            print(" AutoOps AI - Phase 8.4: Workspace Automation & End-to-End Workflow")
            print("=" * 80)
            print(f"Sandbox Workspace: {sandbox_dir}")
            print(f"Provider:          {provider}")
            print(f"Task:              {task.description[:70]}...")
            print("-" * 80)
            print("Starting coordinated engineering workflow execution...")
            print("-" * 80)

        # Execute end-to-end workflow
        result: WorkflowResult = workflow.execute(
            task=task,
            test_target="tests/test_service.py",
            patch_file="src/service.py",
            patch_content=get_fixed_service_code(),
            auto_approve=not interactive,
            approval_callback=interactive_approval_callback if interactive else None,
        )

        if output_json:
            print(json.dumps(result.to_dict(), indent=2))
            return 0 if result.is_verified else 1

        # Display human-readable formatted summary
        print(f"\n[Workflow Status: {result.status.value.upper()}] in {result.duration_seconds:.2f}s")
        print(f"Verified Success: {result.is_verified}")
        print(f"Execution Mode:   {'SIMULATED (Mock Provider)' if result.is_simulated else 'GENUINE (Live LLM)'}\n")

        print("=" * 80)
        print(" WORKFLOW STAGES EXECUTED")
        print("=" * 80)
        for stage in result.stages_completed:
            print(f"  [x] Stage: {stage.value}")

        if result.diagnostic_result:
            print("\n" + "=" * 80)
            print(" INITIAL DIAGNOSTIC RUN (PRE-PATCH)")
            print("=" * 80)
            print(f"Command:   {' '.join(result.diagnostic_result.command)}")
            print(f"Exit Code: {result.diagnostic_result.returncode} (Expected failure reproduced)")
            print(result.diagnostic_result.stdout.strip() or result.diagnostic_result.stderr.strip())

        if result.proposed_patch:
            print("\n" + "=" * 80)
            print(" REVIEWABLE PROPOSED PATCH & UNIFIED DIFF")
            print("=" * 80)
            print(f"Target File: {result.proposed_patch.file_path}")
            print(result.proposed_patch.unified_diff)

        if result.approval_request:
            print("\n" + "=" * 80)
            print(" HUMAN APPROVAL DECISION")
            print("=" * 80)
            print(f"Decision:    {result.approval_request.status.value.upper()}")
            print(f"Decided By:  {result.approval_request.decided_by or 'N/A'}")
            print(f"Reason:      {result.approval_request.decision_reason or 'N/A'}")

        if result.verification_result:
            print("\n" + "=" * 80)
            print(" VERIFICATION TEST RUN (POST-PATCH)")
            print("=" * 80)
            print(f"Command:   {' '.join(result.verification_result.command)}")
            print(f"Exit Code: {result.verification_result.returncode}")
            print(f"Outcome:   {'PASSED - Bug resolved cleanly with zero regressions!' if result.verification_result.is_success else 'FAILED'}")
            print(result.verification_result.stdout.strip())

        print("\n" + "=" * 80)
        print(f" SECURITY & OPERATIONS AUDIT TRAIL ({len(result.audit_log)} events logged)")
        print("=" * 80)
        for ev in result.audit_log[:8]:
            print(f"[{ev['event_type']:20s}] {ev['action']:25s} | Status: {ev['status']:8s} | Actor: {ev['actor_id']}")
        if len(result.audit_log) > 8:
            print(f"... and {len(result.audit_log) - 8} more audit events.")

        print("\n" + "=" * 80)
        print(" Phase 8.4 Practical End-to-End Workflow Demonstration Complete!")
        print("=" * 80)

        return 0 if result.is_verified else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AutoOps Phase 8.4 Workspace Automation & End-to-End Workflow Demo"
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "gemini", "openai", "ollama"],
        default="mock",
        help="LLM provider for agents (default: mock)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (e.g., gemini-2.5-flash)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt human operator interactively for patch approval",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON instead of human-readable report",
    )
    args = parser.parse_args()

    exit_code = run_demo(
        provider=args.provider,
        model=args.model,
        interactive=args.interactive,
        output_json=args.json,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
