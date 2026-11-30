"""agent_tool_use_demo.py - Practical Demonstration of AutoOps Agent Tools & Function Calling.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.2)

Demonstrates:
1. Ingestion of a realistic AutoOps engineering task requiring tool assistance:
   "Analyze the recent test failure in tests/test_rag_pipeline.py, inspect diagnostic details, and produce an evidence-grounded remediation plan."
2. Agent initialization and tool registry discovery exposing:
   - pytest_failure_analyzer
   - evidence_search
   - test_failure_summarizer
   - project_metadata_inspector
3. Model issuing a structured function/tool call request.
4. Controlled validation and execution of the requested tool.
5. Feeding tool execution results back to the model as verified evidence.
6. Generation of a final structured engineering plan incorporating tool-derived facts.
7. Telemetry display: executed tools, execution duration, provider, model, and genuine vs. simulated nature.

Usage:
  # Offline deterministic mock demonstration (default):
  py -3.12 agents/examples/agent_tool_use_demo.py

  # Live Google Gemini demonstration (reads GEMINI_API_KEY from environment):
  py -3.12 agents/examples/agent_tool_use_demo.py --provider gemini

  # Output raw JSON:
  py -3.12 agents/examples/agent_tool_use_demo.py --json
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
    create_tool_planning_agent,
    AgentTask,
    TaskPriority,
    AgentResponse,
    create_default_engineering_tools,
)


def run_demo(
    provider: str = "mock",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    task_description: Optional[str] = None,
    output_json: bool = False,
) -> int:
    """Runs the AutoOps autonomous engineering tool-calling demonstration."""
    if api_key:
        if provider == "gemini":
            os.environ["GEMINI_API_KEY"] = api_key
        elif provider == "openai":
            os.environ["OPENAI_API_KEY"] = api_key
        elif provider == "anthropic":
            os.environ["ANTHROPIC_API_KEY"] = api_key

    print("=" * 80)
    print("AutoOps AI - Phase 8.2: Agent Tools, Function Calling & Intelligent Planning")
    print("=" * 80)

    # 1. Define Engineering Task
    default_task = (
        "Investigate the test failure in tests/test_rag_pipeline.py using available diagnostic tools "
        "and prepare a verified remediation plan."
    )
    desc = task_description or default_task

    print(f"\n[1] TASK RECEIVED:")
    print(f"    Description: {desc}")
    print(f"    Target Workspace: {WORKSPACE_ROOT}")

    task = AgentTask.create(
        description=desc,
        objective="Analyze test failure traceback, diagnose root cause, and produce an evidence-backed remediation plan.",
        priority=TaskPriority.HIGH,
        constraints=[
            "Preserve all 462 passing tests in the regression suite.",
            "Do not execute arbitrary shell commands or code.",
            "Verify all facts using registered diagnostic tools before assuming cause.",
        ],
    )
    print(f"    Task ID: {task.task_id}")
    print(f"    Priority: {task.priority.value.upper()}")
    print(f"    Constraints Count: {len(task.constraints)}")

    # 2. Tool Registry and Discovery
    print(f"\n[2] DISCOVERING REGISTERED ENGINEERING TOOLS:")
    registry = create_default_engineering_tools()
    for tool_name in registry.list_tools():
        tool = registry.get(tool_name)
        param_names = list(tool.parameters.keys())
        print(f"    * {tool.name:<28} [{tool.category:<9}] args: {param_names}")

    # 3. Agent Initialization
    print(f"\n[3] AGENT INITIALIZATION:")
    allow_fallback = (provider == "mock")
    agent = create_tool_planning_agent(
        provider_name=provider,
        model_name=model,
        tool_registry=registry,
        allow_simulated_fallback=allow_fallback,
    )
    print(f"    Agent ID: {agent.agent_id}")
    print(f"    Agent Name: {agent.identity.name}")
    print(f"    Agent Role: {agent.identity.role.value}")
    print(f"    Initial State: {agent.state.value.upper()}")
    print(f"    Exposed Tools: {len(registry)}")

    # 4. Context & Pre-execution Evidence
    print(f"\n[4] PREPARING CONTEXT & INITIAL EVIDENCE:")
    sample_traceback = (
        "FAILED tests/test_rag_pipeline.py::test_gemini_routing - "
        "TypeError: ProviderManager.generate() got an unexpected keyword argument 'provider'"
    )
    agent.context.add_evidence(
        key="test_failure_traceback",
        content=sample_traceback,
        source="tests/test_rag_pipeline.py",
    )
    print(f"    Attached Evidence Items: {len(agent.context.evidence)}")
    for k, v in agent.context.evidence.items():
        print(f"      - {k} (source: {v.get('source', 'unknown')})")

    # 5. Execute Planning Engine with Function Calling Loop
    print(f"\n[5] EXECUTING MULTI-TURN FUNCTION CALLING LOOP...")
    print(f"    Target Provider: {provider}")
    print(f"    Selected Model: {agent.config.model_name or 'default'}")

    response: AgentResponse = agent.execute(task)

    # 6. Display Output
    if output_json:
        print("\n" + json.dumps(response.to_dict(), indent=2))
        return 0 if response.is_success else 1

    print(f"\n[6] EXECUTED TOOLS & FUNCTION CALLING TELEMETRY:")
    if response.executed_tools:
        for idx, t in enumerate(response.executed_tools, start=1):
            print(f"    Call {idx}: Tool `{t.get('tool_name')}` (Status: {t.get('status').upper()}, Duration: {t.get('duration_seconds', 0.0):.2f}s)")
            print(f"           Args   : {t.get('arguments')}")
            res_str = str(t.get('result'))
            if len(res_str) > 120:
                res_str = res_str[:120] + "..."
            print(f"           Result : {res_str}")
    else:
        print("    No tools were executed during this run.")

    print(f"\n[7] FINAL STRUCTURED ENGINEERING RESULT:")
    print("-" * 80)
    print(response.to_markdown())
    print("-" * 80)

    # 8. Display Lifecycle & Provider Telemetry
    print(f"\n[8] AGENT STATE & TELEMETRY SUMMARY:")
    print(f"    Final Agent State   : {response.state.value.upper()}")
    print(f"    Success Status      : {response.is_success}")

    if response.execution_record is not None:
        rec = response.execution_record
        sim_label = "SIMULATED / MOCK (Offline Deterministic)" if rec.is_simulated else "GENUINE HOSTED LLM"
        print(f"    Execution Duration  : {rec.duration_seconds:.2f} seconds")
        print(f"    Provider Used       : {rec.provider_used}")
        print(f"    Model Used          : {rec.model_used}")
        print(f"    Execution Nature    : {sim_label}")
        if rec.token_usage:
            print(f"    Token Usage         : {rec.token_usage}")
        print(f"    Lifecycle Transitions:")
        for t in rec.transitions:
            print(f"      * {t.from_state.value.upper()} -> {t.to_state.value.upper()} (Reason: {t.reason})")

    if response.unresolved_issues:
        print(f"\n    Unresolved Issues ({len(response.unresolved_issues)}):")
        for u in response.unresolved_issues:
            print(f"      - {u}")

    print("\n" + "=" * 80)
    print("Phase 8.2 demonstration completed.")
    print("=" * 80)
    return 0 if response.is_success else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoOps Agent Tools & Function Calling Demo")
    parser.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "gemini", "openai", "ollama"],
        help="LLM provider to use (default: mock)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Specific model name (defaults to provider default, e.g. gemini-2.5-flash)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Explicit API key for live provider (defaults to GEMINI_API_KEY from environment)",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Custom engineering task description",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON response",
    )
    args = parser.parse_args()

    exit_code = run_demo(
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        task_description=args.task,
        output_json=args.json,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
