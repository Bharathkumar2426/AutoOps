"""agent_collaboration_demo.py - Practical Multi-Agent Collaboration Demonstration.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.3)

Demonstrates:
1. Ingestion of a realistic software engineering investigation task:
   "Investigate the test suite failure in tests/test_rag_pipeline.py::test_gemini_routing,
   correlate runtime system logs, inspect caller-callee code boundaries in ProviderManager,
   and isolate the root cause with an actionable remediation plan."
2. MultiAgentOrchestrator coordinating specialized engineering agents:
   - CoordinatorAgent: Decomposes workflow, delegates, and synthesizes report.
   - TestingAgent: Analyzes failing test assertions, stack traces, and test boundaries.
   - LogAnalysisAgent: Analyzes execution logs, detects anomalies, and constructs timeline.
   - CodeAnalysisAgent: Inspects source code, caller-callee contracts, and parameter passing.
   - DebuggingAgent: Synthesizes upstream findings into root cause analysis and code remediation.
3. Structured inter-agent communication via MessageBus with full audit log.
4. Dependency-aware topological execution and scoped context isolation.
5. Synthesis of a final EngineeringInvestigationReport.
6. Honest telemetry reporting (genuine Gemini vs. simulated mock execution).

Usage:
  # Offline deterministic mock demonstration (default):
  py -3.12 agents/examples/agent_collaboration_demo.py

  # Live Google Gemini demonstration (reads GEMINI_API_KEY from environment):
  py -3.12 agents/examples/agent_collaboration_demo.py --provider gemini

  # Output raw JSON:
  py -3.12 agents/examples/agent_collaboration_demo.py --json
"""

import sys
import os
import argparse
import json
from typing import Optional

# Ensure workspace root is in sys.path
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from agents import (
    create_orchestrator,
    AgentTask,
    TaskPriority,
    CollaborationResult,
    EngineeringInvestigationReport,
)


def build_demo_task() -> AgentTask:
    """Constructs a realistic software engineering task with concrete failure evidence."""
    sample_pytest_output = (
        "=================================== FAILURES ===================================\n"
        "______________________________ test_gemini_routing _____________________________\n"
        "tests/test_rag_pipeline.py:84: in test_gemini_routing\n"
        "    response = manager.generate(request=request, provider='gemini')\n"
        "E   TypeError: ProviderManager.generate() got an unexpected keyword argument 'provider'\n"
        "----------------------------- Captured stdout call -----------------------------\n"
        "[AutoOps] Initializing ProviderManager with providers: ['mock', 'gemini']\n"
        "=========================== short test summary info ===========================\n"
        "FAILED tests/test_rag_pipeline.py::test_gemini_routing - TypeError: ProviderManager.generate() got an unexpected keyword argument 'provider'\n"
        "============================== 1 failed in 0.12s ==============================="
    )

    sample_execution_logs = (
        "2026-11-30 10:14:02.100 [INFO] ProviderManager: Loaded provider registry (providers=['mock', 'gemini'])\n"
        "2026-11-30 10:14:02.102 [DEBUG] Dispatching request id=req_fa9201 to provider router\n"
        "2026-11-30 10:14:02.105 [ERROR] ProviderManager: TypeError encountered during call to generate()\n"
        "2026-11-30 10:14:02.106 [ERROR] Traceback (most recent call last):\n"
        "  File 'tests/test_rag_pipeline.py', line 84, in test_gemini_routing\n"
        "    response = manager.generate(request=request, provider='gemini')\n"
        "TypeError: ProviderManager.generate() got an unexpected keyword argument 'provider'\n"
        "2026-11-30 10:14:02.110 [CRITICAL] Pipeline execution aborted due to unhandled caller exception."
    )

    sample_source_code = (
        "# File: llm/providers/manager.py\n"
        "class ProviderManager:\n"
        "    def generate(self, request: LLMRequest) -> LLMResponse:\n"
        "        \"\"\"Executes request against designated or default provider.\"\"\"\n"
        "        target = request.provider or self.default_provider\n"
        "        provider = self.get_provider(target)\n"
        "        return provider.generate(request)\n"
        "\n"
        "# File: tests/test_rag_pipeline.py\n"
        "def test_gemini_routing(manager: ProviderManager):\n"
        "    request = LLMRequest(prompt='Analyze architecture')\n"
        "    # Line 84: Caller passes 'provider' as keyword argument instead of setting request.provider\n"
        "    response = manager.generate(request=request, provider='gemini')\n"
        "    assert response is not None\n"
    )

    return AgentTask(
        description=(
            "Investigate the test suite failure in tests/test_rag_pipeline.py::test_gemini_routing, "
            "correlate runtime system logs, inspect caller-callee code boundaries in ProviderManager, "
            "and isolate the root cause with an actionable remediation plan."
        ),
        priority=TaskPriority.HIGH,
        context_hints={
            "pytest_output": sample_pytest_output,
            "execution_logs": sample_execution_logs,
            "source_code": sample_source_code,
            "repository": "AutoOps",
            "phase": "Phase 8.3",
        },
    )


def run_demo(
    provider: str = "mock",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    output_json: bool = False,
) -> int:
    """Runs the AutoOps multi-agent collaboration demonstration."""
    if api_key:
        if provider == "gemini":
            os.environ["GEMINI_API_KEY"] = api_key

    # Initialize MultiAgentOrchestrator
    orchestrator = create_orchestrator(
        provider_name=provider,
        model_name=model,
    )

    task = build_demo_task()

    if not output_json:
        print("=" * 80)
        print(" AutoOps AI - Phase 8.3: Multi-Agent Collaboration & Orchestration")
        print("=" * 80)
        print(f"Task ID:          {task.task_id}")
        print(f"Provider:         {provider}")
        print(f"Assigned Agents:  {len(orchestrator.list_registered_agents())} specialized agents")
        for ag in orchestrator.list_registered_agents():
            print(f"  - {ag['name']:20s} [{ag['role']}]")
        print("-" * 80)
        print("Executing dependency-aware multi-agent investigation workflow...")
        print("-" * 80)

    # Execute multi-agent orchestration
    result: CollaborationResult = orchestrator.orchestrate(task=task)

    if output_json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    # Human-readable formatted terminal output
    print(f"\n[Collaboration Status: {result.status.upper()}] in {result.duration_seconds:.2f}s")
    print(f"Total Inter-Agent Messages: {result.total_messages}")
    print(f"Execution Mode: {'SIMULATED (Mock Provider)' if result.is_simulated else 'GENUINE (Live LLM Provider)'}\n")

    print("=" * 80)
    print(" INTER-AGENT MESSAGE AUDIT TRAIL")
    print("=" * 80)
    for msg in result.audit_log:
        sender = f"{msg['sender_role']}"
        receiver = f"{msg['receiver_role']}"
        mtype = msg['message_type'].upper()
        subtask_id = msg.get('subtask_id') or 'workflow'
        print(f"[{mtype:15s}] {sender:18s} -> {receiver:18s} | Subtask: {subtask_id}")
        content = msg.get("content", {})
        if "title" in content:
            print(f"   Title:   {content['title']}")
        if "message" in content:
            print(f"   Message: {content['message']}")
        if "error" in content:
            print(f"   Error:   {content['error']}")

    print("\n" + "=" * 80)
    print(" FINAL ENGINEERING INVESTIGATION REPORT")
    print("=" * 80)
    print(result.report.to_markdown())

    print("\n" + "=" * 80)
    print(" Multi-Agent Collaboration Verification Complete!")
    print("=" * 80)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AutoOps Phase 8.3 Multi-Agent Collaboration & Orchestration Demo"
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
        "--api-key",
        type=str,
        default=None,
        help="API key for genuine provider (optional, can also use GEMINI_API_KEY env var)",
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
        api_key=args.api_key,
        output_json=args.json,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
