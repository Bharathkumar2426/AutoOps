"""agent_planning_demo.py - Practical Demonstration of AutoOps Autonomous Planning Agent.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Demonstrates:
1. Ingestion of a real AutoOps engineering task:
   "Investigate why the AutoOps test suite is failing and prepare a step-by-step investigation plan."
2. Agent initialization and lifecycle state transitions.
3. Task understanding, constraints, and repository evidence context preparation.
4. Structured EngineeringPlan generation with strictly separated facts vs assumptions.
5. Telemetry display: final agent state, provider/model identity, and genuine vs. simulated execution flag.

Usage:
  # Offline deterministic mock demonstration (default):
  py -3.12 agents/examples/agent_planning_demo.py

  # Live Google Gemini demonstration (reads GEMINI_API_KEY from environment):
  py -3.12 agents/examples/agent_planning_demo.py --provider gemini

  # Output in JSON format:
  py -3.12 agents/examples/agent_planning_demo.py --json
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
    create_planning_agent,
    AgentTask,
    TaskPriority,
    AgentState,
    AgentResponse,
)


def run_demo(
    provider: str = "mock",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    task_description: Optional[str] = None,
    output_json: bool = False,
) -> int:
    """Runs the AutoOps autonomous engineering planning demonstration."""
    if api_key:
        if provider == "gemini":
            os.environ["GEMINI_API_KEY"] = api_key
        elif provider == "openai":
            os.environ["OPENAI_API_KEY"] = api_key
        elif provider == "anthropic":
            os.environ["ANTHROPIC_API_KEY"] = api_key
    print("=" * 80)
    print("AutoOps AI - Phase 8.1: Autonomous Engineering Agent Planning Demonstration")
    print("=" * 80)

    # 1. Define Engineering Task
    default_task = (
        "Investigate why the AutoOps test suite is failing and prepare a step-by-step investigation plan."
    )
    desc = task_description or default_task

    print(f"\n[1] TASK RECEIVED:")
    print(f"    Description: {desc}")
    print(f"    Target Workspace: {WORKSPACE_ROOT}")

    task = AgentTask.create(
        description=desc,
        objective="Diagnose test suite failure root causes, correlate assertions with code, and verify regression safety.",
        constraints=[
            "Preserve all existing 437 passing tests across Phase 1-7 baselines.",
            "Do not modify test assertions merely to achieve passing results.",
            "Maintain backward compatibility with existing public APIs.",
            "Strictly separate known facts from working assumptions.",
            "Do not execute shell commands or modify files during planning.",
        ],
        priority=TaskPriority.HIGH,
        context_hints={
            "failing_tests": [
                "tests/test_rag_chunking_embeddings_storage.py::test_sentence_transformer_missing_package",
                "tests/test_rag_retrieval.py::test_cross_encoder_missing_package"
            ],
            "symptom": "OptionalDependencyError expected when package missing, but failed when sentence-transformers is installed.",
            "regression_baseline": "437 tests passing",
        },
    )

    print(f"    Task ID: {task.task_id}")
    print(f"    Priority: {task.priority.value.upper()}")
    print(f"    Constraints Count: {len(task.constraints)}")

    # 2. Initialize Agent
    print(f"\n[2] AGENT INITIALIZATION:")
    agent = create_planning_agent(
        provider_name=provider,
        model_name=model,
        name="AutoOpsEngineeringPlanner",
    )
    print(f"    Agent ID: {agent.agent_id}")
    print(f"    Agent Name: {agent.identity.name}")
    print(f"    Agent Role: {agent.identity.role.value}")
    print(f"    Initial State: {agent.state.value.upper()}")
    print(f"    Capabilities: {', '.join(agent.identity.capabilities)}")

    # 3. Context Preparation
    print(f"\n[3] PREPARING CONTEXT & EVIDENCE:")
    # Add real repository evidence
    agent.context.add_evidence(
        key="pytest_failure_trace",
        content=(
            "FAILED tests/test_rag_chunking_embeddings_storage.py::test_sentence_transformer_missing_package\n"
            "Failed: DID NOT RAISE OptionalDependencyError\n"
            "FAILED tests/test_rag_retrieval.py::test_cross_encoder_missing_package\n"
            "Failed: DID NOT RAISE OptionalDependencyError"
        ),
        source="tests/test_rag_chunking_embeddings_storage.py",
        metadata={"runner": "pytest", "exit_code": 1},
    )
    agent.context.add_evidence(
        key="local_embeddings_loader",
        content=(
            "try:\n"
            "    from sentence_transformers import SentenceTransformer\n"
            "except ImportError as e:\n"
            "    raise OptionalDependencyError(...)"
        ),
        source="rag/embeddings/local_embeddings.py",
    )
    evidence_count = len(agent.context.evidence)
    print(f"    Attached Evidence Items: {evidence_count}")
    for k in agent.context.evidence:
        print(f"      - {k} (source: {agent.context.evidence[k]['source']})")

    # 4. Generate Execution Plan
    print(f"\n[4] EXECUTING PLANNING ENGINE...")
    print(f"    Requested Provider: {provider}")
    if model:
        print(f"    Requested Model: {model}")

    response: AgentResponse = agent.execute(task)

    # 5. Display Result
    if output_json:
        print("\n" + json.dumps(response.to_dict(), indent=2))
        return 0 if response.is_success else 1

    print(f"\n[5] STRUCTURED PLANNING RESULT:")
    print("-" * 80)
    print(response.to_markdown())
    print("-" * 80)

    # 6. Display Lifecycle & Provider Telemetry
    print(f"\n[6] AGENT STATE & TELEMETRY SUMMARY:")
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

    print("\n" + "=" * 80)
    print("Demonstration successfully completed.")
    print("=" * 80)
    return 0 if response.is_success else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoOps Agent Planning Demonstration")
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
        help="Explicit API key for live provider (defaults to GEMINI_API_KEY / OPENAI_API_KEY from environment)",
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
