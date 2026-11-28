"""application_examples.py - Practical AutoOps Structured Output & Tool Integration Examples.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Demonstrates 7 deterministic, offline scenarios:
1. Structured Error Analysis (Pydantic schema validation).
2. Structured Test Failure Diagnosis.
3. Register and invoke a harmless log-search tool.
4. Human approval requirement: Sensitive action blocked before approval.
5. Approval workflow: Demonstrates explicit approval, denial, and audit records.
6. Token-budget-aware multi-turn debugging conversation.
7. End-to-end integrated application orchestration.
"""

import sys
import os
import json
from typing import Dict, Any, List

# Ensure repository root is on sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from llm.structured.schemas import (
    ErrorAnalysisOutput,
    TestFailureAnalysisOutput,
    DebuggingRecommendationsOutput,
    CodeReviewOutput,
    PerformanceAnalysisOutput,
)
from llm.structured.output_parser import StructuredOutputParser
from llm.tools.tool_schemas import ToolParameter, ToolCallRequest, ToolExecutionStatus
from llm.tools.tool_registry import ToolRegistry
from llm.tools.approval import ApprovalManager, ApprovalStatus
from llm.tools.tool_executor import ToolExecutor
from llm.conversation.manager import ConversationManager, HistoryStrategy
from llm.application.orchestrator import LLMApplicationOrchestrator
from llm.providers.base import BaseLLMProvider, LLMRequest, LLMResponse, UsageInfo
from llm.providers.config import ProviderConfig
from llm.providers.manager import ProviderManager
from llm.prompting.autoops_prompts import ERROR_LOG_TEMPLATE


class SimulatedScriptedProvider(BaseLLMProvider):
    """Deterministic offline provider emitting controlled JSON or text for demonstration verification."""

    def __init__(self, canned_response: str, name: str = "scripted-assistant"):
        super().__init__(name=name, config=ProviderConfig(provider="mock", model="autoops-sim-v2"))
        self.canned_response = canned_response

    def check_availability(self) -> bool:
        return True

    def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            text=self.canned_response,
            provider=self.name,
            model=self.config.model,
            usage=UsageInfo(input_tokens=120, output_tokens=85, total_tokens=205),
            finish_reason="stop",
            latency_seconds=0.012,
            metadata={"simulated": True}
        )


# ==============================================================================
# 1. Structured Error Analysis Example
# ==============================================================================

def example_structured_error_analysis() -> ErrorAnalysisOutput:
    """Demonstrates parsing raw LLM JSON into ErrorAnalysisOutput Pydantic model."""
    raw_llm_json = """
    ```json
    {
      "error_summary": "PostgreSQL database connection refused on port 5432.",
      "observed_evidence": [
        "ConnectionRefusedError: [Errno 111] Connection refused to localhost:5432",
        "Stack trace in autoops/db/session.py:42"
      ],
      "possible_explanations": [
        "PostgreSQL container is stopped or crashing on startup",
        "DATABASE_URL port is mismatched in staging configuration"
      ],
      "confidence": "HIGH",
      "uncertainty_notes": "Cannot determine container state without inspecting docker daemon.",
      "suggested_investigation_steps": [
        "Run pg_isready -h localhost -p 5432",
        "Inspect container status via docker ps -a"
      ]
    }
    ```
    """
    parser = StructuredOutputParser(ErrorAnalysisOutput)
    return parser.parse(raw_llm_json)


# ==============================================================================
# 2. Structured Test Failure Diagnosis Example
# ==============================================================================

def example_structured_test_failure() -> TestFailureAnalysisOutput:
    """Demonstrates parsing test failure diagnosis into TestFailureAnalysisOutput."""
    raw_llm_json = """
    {
      "test_name": "tests.test_worker.test_calculate_summary",
      "failure_summary": "AssertionError: expected avg_duration 45.0, observed 0.0",
      "error_details": "assert 0.0 == 45.0 at tests/test_worker.py:88",
      "possible_causes": [
        "Completed jobs list was unpopulated before summary calculation",
        "Filter condition 'j.is_completed()' excluded all synthetic batch jobs"
      ],
      "suggested_debugging_steps": [
        "Inspect Job.status values before calculate_summary call",
        "Verify job fixture completes before assertions execute"
      ]
    }
    """
    parser = StructuredOutputParser(TestFailureAnalysisOutput)
    return parser.parse(raw_llm_json)


# ==============================================================================
# 3. Tool Registration & Harmless Execution Example
# ==============================================================================

def example_harmless_tool_execution() -> Dict[str, Any]:
    """Demonstrates registering and invoking a read-only log-search tool."""
    registry = ToolRegistry()

    # Define harmless application function
    def search_application_logs(query: str, max_results: int = 5) -> List[str]:
        sample_logs = [
            "[INFO] 12:00:01 Worker started",
            "[ERROR] 12:00:05 Connection refused to db:5432",
            "[WARN] 12:00:06 Retrying DB connection in 2s",
            "[ERROR] 12:00:08 Connection refused to db:5432",
        ]
        return [line for line in sample_logs if query.lower() in line.lower()][:max_results]

    registry.register(
        name="search_application_logs",
        func=search_application_logs,
        description="Search application log files for error keywords without modifying files.",
        parameters={
            "query": ToolParameter(name="query", type="string", description="Substring search query", required=True),
            "max_results": ToolParameter(name="max_results", type="integer", description="Maximum lines to return", required=False, default=5)
        },
        requires_approval=False
    )

    executor = ToolExecutor(registry)
    call_req = ToolCallRequest(
        call_id="call_log_1",
        tool_name="search_application_logs",
        arguments={"query": "Connection refused", "max_results": 2}
    )

    result = executor.execute(call_req)
    return result.to_dict()


# ==============================================================================
# 4 & 5. Approval-Required Tool (Pending, Approved, Denied)
# ==============================================================================

def example_approval_workflow() -> Dict[str, Any]:
    """Demonstrates the complete human-in-the-loop approval lifecycle."""
    registry = ToolRegistry()
    approval_manager = ApprovalManager()

    # Sensitive action: Restarting a background worker
    def restart_background_service(service_name: str) -> str:
        return f"Service '{service_name}' successfully signaled for graceful restart."

    registry.register(
        name="restart_background_service",
        func=restart_background_service,
        description="Restarts a background worker daemon.",
        parameters={
            "service_name": ToolParameter(name="service_name", type="string", description="Name of service", required=True)
        },
        requires_approval=True
    )

    executor = ToolExecutor(registry, approval_manager)
    req = ToolCallRequest(
        call_id="call_restart_1",
        tool_name="restart_background_service",
        arguments={"service_name": "analytics-worker"}
    )

    # Step 1: Initial call without approval -> Blocked as APPROVAL_REQUIRED
    res_unapproved = executor.execute(req)
    req_id = res_unapproved.result["approval_request_id"]

    # Step 2: Operator denies the request
    approval_manager.deny(req_id, reason="Restart disallowed during active batch window")
    res_denied = executor.execute(req, approval_id=req_id)

    # Step 3: New request created and explicitly approved
    req2 = ToolCallRequest(
        call_id="call_restart_2",
        tool_name="restart_background_service",
        arguments={"service_name": "analytics-worker"}
    )
    res_req2 = executor.execute(req2)
    req2_id = res_req2.result["approval_request_id"]
    approval_manager.approve(req2_id, reason="Maintenance window authorized by SRE lead")
    res_approved = executor.execute(req2, approval_id=req2_id)

    return {
        "step1_unapproved_status": res_unapproved.status.value,
        "step2_denied_status": res_denied.status.value,
        "step3_approved_status": res_approved.status.value,
        "step3_execution_result": res_approved.result
    }


# ==============================================================================
# 6. Conversation Management with Token Budget Pruning
# ==============================================================================

def example_conversation_management() -> Dict[str, Any]:
    """Demonstrates multi-turn conversation tracking with token budget enforcement."""
    conv = ConversationManager(max_context_tokens=150, strategy=HistoryStrategy.TOKEN_BUDGET)

    conv.add_system_message("You are an AutoOps incident response assistant.")
    conv.add_user_message("Turn 1: Database connection is timing out at 10.0.1.5.")
    conv.add_assistant_message("Turn 1 Reply: Checking connection pool size and network routes.")
    conv.add_user_message("Turn 2: Pool size is 10/10, all in active state.")
    conv.add_assistant_message("Turn 2 Reply: All slots occupied. Possible unclosed session leak.")
    conv.add_user_message("Turn 3: What is the recommended query to check active clients?")

    # Context retrieval respects budget while preserving system prompt
    context_msgs = conv.get_context_messages()
    return {
        "total_messages_recorded": conv.message_count(),
        "context_messages_returned": len(context_msgs),
        "preserved_system_message": context_msgs[0].content,
        "most_recent_user_message": context_msgs[-1].content
    }


# ==============================================================================
# 7. End-to-End Orchestrated Workflow
# ==============================================================================

def example_orchestrated_workflow() -> Dict[str, Any]:
    """Demonstrates end-to-end orchestration uniting prompt templates, providers, schemas, and tools."""
    # Register tool
    registry = ToolRegistry()
    def get_service_health(service_name: str) -> Dict[str, str]:
        return {"service": service_name, "status": "DEGRADED", "active_connections": "20/20"}

    registry.register(
        name="get_service_health",
        func=get_service_health,
        description="Fetches live telemetry status for a service.",
        parameters={
            "service_name": ToolParameter(name="service_name", type="string", description="Service name", required=True)
        }
    )

    # Simulated model output requesting tool call
    simulated_output = json.dumps({
      "tool_call": {
        "id": "call_health_99",
        "name": "get_service_health",
        "arguments": {"service_name": "postgres_pool"}
      }
    })

    scripted_prov = SimulatedScriptedProvider(canned_response=simulated_output)
    pm = ProviderManager()
    pm.register_provider("mock", scripted_prov, is_default=True)

    orchestrator = LLMApplicationOrchestrator(
        provider_manager=pm,
        tool_registry=registry
    )

    res = orchestrator.run_task(
        user_input="Check health of postgres_pool service",
        provider_name="mock"
    )

    return {
        "provider_used": res.provider_used,
        "tool_invoked": res.tool_calls[0].tool_name if res.tool_calls else None,
        "tool_execution_status": res.tool_results[0].status.value if res.tool_results else None,
        "tool_output": res.tool_results[0].result if res.tool_results else None
    }


def run_all_application_examples():
    """Runs all 7 Phase 6.3 demonstrations."""
    print("=" * 80)
    print("AutoOps AI - Phase 6.3 Practical Application Demonstrations (Offline Mock)")
    print("=" * 80)

    print("\n[Demo 1: Structured Error Analysis Schema]")
    r1 = example_structured_error_analysis()
    print(f"Summary: {r1.error_summary}")
    print(f"Evidence: {r1.observed_evidence}")
    print(f"Confidence: {r1.confidence}")

    print("\n[Demo 2: Structured Test Failure Analysis Schema]")
    r2 = example_structured_test_failure()
    print(f"Test: {r2.test_name} -> {r2.failure_summary}")

    print("\n[Demo 3: Read-Only Log Search Tool Execution]")
    r3 = example_harmless_tool_execution()
    print(f"Tool Status: {r3['status']}, Matches: {r3['result']}")

    print("\n[Demo 4 & 5: Human Approval Lifecycle]")
    r4 = example_approval_workflow()
    print(f"1. Unapproved Call -> {r4['step1_unapproved_status']}")
    print(f"2. Denied Call     -> {r4['step2_denied_status']}")
    print(f"3. Approved Call   -> {r4['step3_approved_status']} ({r4['step3_execution_result']})")

    print("\n[Demo 6: Context-Window-Aware Conversation Management]")
    r6 = example_conversation_management()
    print(f"Recorded: {r6['total_messages_recorded']} msgs | Returned in Budget: {r6['context_messages_returned']} msgs")

    print("\n[Demo 7: End-to-End Application Orchestrator]")
    r7 = example_orchestrated_workflow()
    print(f"Orchestration Tool Call: {r7['tool_invoked']} -> Status: {r7['tool_execution_status']}")
    print(f"Tool Result: {r7['tool_output']}")

    print("\n" + "=" * 80)
    print("All 7 Phase 6.3 demonstrations executed successfully.")
    print("=" * 80)


if __name__ == "__main__":
    run_all_application_examples()
