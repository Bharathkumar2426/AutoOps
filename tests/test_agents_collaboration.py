"""test_agents_collaboration.py - Comprehensive Test Suite for Multi-Agent Collaboration.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.3)

Tests:
1. Message Protocols: AgentMessage validation, serialization, MessageBus routing and isolation.
2. Collaboration Context: SubTask status tracking, dependency management, scoped context isolation.
3. Specialized Agents: TestingAgent, LogAnalysisAgent, CodeAnalysisAgent, DebuggingAgent, CoordinatorAgent.
4. MultiAgentOrchestrator: Dependency-aware topological execution, failure isolation, blocked propagation.
5. Report Synthesis: EngineeringInvestigationReport Markdown formatting and metrics.
6. Telemetry & Simulation Flag: Honest reporting of mock vs genuine provider execution.
7. Backward Compatibility: Phase 8.1 & 8.2 agent factories and planners remain intact.
"""

import pytest
import time
from typing import Dict, Any

from agents import (
    AgentRole,
    AgentTask,
    TaskPriority,
    MessageType,
    AgentMessage,
    MessageBus,
    MessageValidationError,
    SubTaskStatus,
    SubTask,
    SharedCollaborationContext,
    EngineeringInvestigationReport,
    CollaborationResult,
    MultiAgentOrchestrator,
    SpecializedAgent,
    CoordinatorAgent,
    TestingAgent,
    LogAnalysisAgent,
    CodeAnalysisAgent,
    DebuggingAgent,
    create_orchestrator,
    create_planning_agent,
    create_tool_planning_agent,
    DeterministicAgentMockProvider,
)
from llm.providers.manager import ProviderManager


# =====================================================================
# 1. Message Protocols & MessageBus
# =====================================================================

def test_agent_message_validation_and_serialization():
    """Verifies AgentMessage validation, serialization, and reconstruction."""
    msg = AgentMessage(
        task_id="task_test_01",
        sender_id="agent_testing",
        sender_role=AgentRole.TESTING_ENGINEER,
        receiver_id="agent_coordinator",
        receiver_role=AgentRole.COORDINATOR,
        message_type=MessageType.FINDINGS,
        content={"failed_test": "test_routing", "exception": "TypeError"},
        subtask_id="subtask_01",
    )
    assert msg.task_id == "task_test_01"
    assert msg.sender_role == AgentRole.TESTING_ENGINEER
    assert msg.receiver_role == AgentRole.COORDINATOR

    data = msg.to_dict()
    assert data["message_type"] == "findings"
    assert data["sender_role"] == "testing_engineer"

    reconstructed = AgentMessage.from_dict(data)
    assert reconstructed.task_id == msg.task_id
    assert reconstructed.sender_id == msg.sender_id
    assert reconstructed.message_type == msg.message_type
    assert reconstructed.content == msg.content


def test_agent_message_invalid_fields_raise():
    """Verifies that empty IDs or invalid roles raise MessageValidationError."""
    with pytest.raises(MessageValidationError, match="task_id"):
        AgentMessage(
            task_id="",
            sender_id="s1",
            sender_role=AgentRole.TESTING_ENGINEER,
            receiver_id="r1",
            receiver_role=AgentRole.COORDINATOR,
            message_type=MessageType.PROGRESS_UPDATE,
            content={},
        )

    with pytest.raises(MessageValidationError, match="sender_id"):
        AgentMessage(
            task_id="t1",
            sender_id="",
            sender_role=AgentRole.TESTING_ENGINEER,
            receiver_id="r1",
            receiver_role=AgentRole.COORDINATOR,
            message_type=MessageType.PROGRESS_UPDATE,
            content={},
        )

    with pytest.raises(MessageValidationError, match="Invalid sender_role"):
        AgentMessage(
            task_id="t1",
            sender_id="s1",
            sender_role="invalid_role_xyz",  # type: ignore
            receiver_id="r1",
            receiver_role=AgentRole.COORDINATOR,
            message_type=MessageType.PROGRESS_UPDATE,
            content={},
        )


def test_message_bus_routing_and_isolation():
    """Verifies thread-safe routing, task scoping, and audit logging."""
    bus = MessageBus()

    msg1 = AgentMessage(
        task_id="task_A",
        sender_id="agent_coord",
        sender_role=AgentRole.COORDINATOR,
        receiver_id="agent_test",
        receiver_role=AgentRole.TESTING_ENGINEER,
        message_type=MessageType.TASK_ASSIGNMENT,
        content={"subtask": "test_failure"},
    )
    msg2 = AgentMessage(
        task_id="task_B",
        sender_id="agent_coord",
        sender_role=AgentRole.COORDINATOR,
        receiver_id="agent_log",
        receiver_role=AgentRole.LOG_INVESTIGATOR,
        message_type=MessageType.TASK_ASSIGNMENT,
        content={"subtask": "log_analysis"},
    )
    bus.send(msg1)
    bus.send(msg2)

    assert len(bus) == 2
    task_a_msgs = bus.get_messages_for_task("task_A")
    assert len(task_a_msgs) == 1
    assert task_a_msgs[0].task_id == "task_A"

    task_b_msgs = bus.get_messages_for_task("task_B")
    assert len(task_b_msgs) == 1
    assert task_b_msgs[0].task_id == "task_B"

    # Agent specific lookup
    agent_test_msgs = bus.get_messages_for_agent("agent_test")
    assert len(agent_test_msgs) == 1
    assert agent_test_msgs[0].receiver_id == "agent_test"

    # Audit log
    audit_a = bus.get_audit_log(task_id="task_A")
    assert len(audit_a) == 1
    assert audit_a[0]["content"]["subtask"] == "test_failure"


# =====================================================================
# 2. Shared Collaboration Context & Scoped Isolation
# =====================================================================

def test_shared_collaboration_context_and_scoped_views():
    """Verifies evidence storage, subtask tracking, and role-scoped context isolation."""
    task = AgentTask(description="Investigate bug in production service", context_hints={})
    ctx = SharedCollaborationContext(overall_task=task)

    # Add evidence
    ctx.add_evidence("pytest_output", "FAILED test_auth - AssertionError")
    ctx.add_evidence("service_logs", "ERROR: Unauthorized token")
    ctx.add_evidence("secret_env", "PRIVATE_KEY=xyz")

    # Add subtask 1 (Testing)
    st1 = SubTask(
        subtask_id="st1",
        title="Analyze Tests",
        description="Analyze test output",
        assigned_role=AgentRole.TESTING_ENGINEER,
        evidence_keys=["pytest_output"],
    )
    # Add subtask 2 (Debugging) depending on st1
    st2 = SubTask(
        subtask_id="st2",
        title="Debug Root Cause",
        description="Synthesize findings",
        assigned_role=AgentRole.DEBUGGER,
        dependencies=["st1"],
        evidence_keys=["service_logs"],
    )
    ctx.add_subtask(st1)
    ctx.add_subtask(st2)

    # Scoped context for st1: must only see pytest_output, not service_logs or secret_env
    scoped1 = ctx.get_scoped_context("st1", AgentRole.TESTING_ENGINEER)
    assert "pytest_output" in scoped1["relevant_evidence"]
    assert "service_logs" not in scoped1["relevant_evidence"]
    assert "secret_env" not in scoped1["relevant_evidence"]
    assert scoped1["prerequisite_findings"] == {}

    # Complete st1
    ctx.record_findings("st1", "agent_test", {"assertion": "expected 200 got 401"}, duration=0.05)
    assert ctx.get_subtask("st1").status == SubTaskStatus.COMPLETED

    # Scoped context for st2: sees service_logs and findings from st1
    scoped2 = ctx.get_scoped_context("st2", AgentRole.DEBUGGER)
    assert "service_logs" in scoped2["relevant_evidence"]
    assert "pytest_output" not in scoped2["relevant_evidence"]
    assert "st1" in scoped2["prerequisite_findings"]
    assert scoped2["prerequisite_findings"]["st1"]["assertion"] == "expected 200 got 401"


# =====================================================================
# 3. Specialized Agents Individual Functionality
# =====================================================================

def test_testing_agent_analysis():
    """Verifies TestingAgent extracts failure type, target test, and assertion."""
    agent = TestingAgent()
    agent.initialize()

    subtask = SubTask(
        subtask_id="sub_test",
        title="Analyze test failure",
        description="Diagnose pytest failure output",
        assigned_role=AgentRole.TESTING_ENGINEER,
    )
    scoped_context = {
        "task_id": "task_demo",
        "relevant_evidence": {
            "pytest_output": (
                "FAILED tests/test_api.py::test_login - AssertionError: assert 401 == 200\n"
                '  File "tests/test_api.py", line 45, in test_login'
            )
        },
    }

    findings = agent.execute_subtask(subtask, scoped_context)
    assert "target_test" in findings
    assert "AssertionError" in findings["failure_type"]
    assert "401 == 200" in findings["assertion_details"]


def test_log_analysis_agent():
    """Verifies LogAnalysisAgent parses error counts and anomalies."""
    agent = LogAnalysisAgent()
    agent.initialize()

    subtask = SubTask(
        subtask_id="sub_log",
        title="Analyze logs",
        description="Examine runtime logs",
        assigned_role=AgentRole.LOG_INVESTIGATOR,
    )
    scoped_context = {
        "task_id": "task_demo",
        "relevant_evidence": {
            "execution_logs": (
                "2026-11-30 12:00:01 [INFO] Service started\n"
                "2026-11-30 12:00:03 [ERROR] Database connection timed out\n"
                "2026-11-30 12:00:04 [CRITICAL] Unhandled OperationalError"
            )
        },
    }

    findings = agent.execute_subtask(subtask, scoped_context)
    assert findings["error_count"] >= 2
    assert len(findings["detected_anomalies"]) >= 1
    assert "Database connection" in findings["primary_log_signature"] or "ERROR" in findings["primary_log_signature"]


def test_code_analysis_agent():
    """Verifies CodeAnalysisAgent inspects function signatures and contracts."""
    agent = CodeAnalysisAgent()
    agent.initialize()

    subtask = SubTask(
        subtask_id="sub_code",
        title="Analyze source code",
        description="Inspect caller-callee boundaries",
        assigned_role=AgentRole.CODE_ANALYST,
    )
    scoped_context = {
        "task_id": "task_demo",
        "relevant_evidence": {
            "source_code": (
                "def authenticate(username: str, token: str) -> bool:\n"
                "    pass\n"
                "# Caller passed unexpected keyword argument 'password'"
            )
        },
    }

    findings = agent.execute_subtask(subtask, scoped_context)
    assert "authenticate" in findings["suspect_functions"]
    assert len(findings["contract_mismatches"]) >= 1


def test_debugging_agent_synthesis():
    """Verifies DebuggingAgent synthesizes upstream findings into root cause and fix."""
    agent = DebuggingAgent()
    agent.initialize()

    subtask = SubTask(
        subtask_id="sub_debug",
        title="Synthesize root cause",
        description="Determine root cause and fix",
        assigned_role=AgentRole.DEBUGGER,
    )
    scoped_context = {
        "task_id": "task_demo",
        "prerequisite_findings": {
            "sub_test": {"test_diagnostic_summary": "AssertionError: 401 == 200 in test_login"},
            "sub_log": {"log_analysis_summary": "Database connection timed out at 12:00:03"},
            "sub_code": {"code_analysis_summary": "Signature mismatch in authenticate()"},
        },
        "relevant_evidence": {},
    }

    findings = agent.execute_subtask(subtask, scoped_context)
    assert "root_cause" in findings
    assert findings["confidence_score"] >= 0.8
    assert len(findings["contributing_factors"]) == 3
    assert "recommended_fix" in findings
    assert len(findings["verification_steps"]) >= 1


# =====================================================================
# 4. MultiAgentOrchestrator End-to-End & Topological Execution
# =====================================================================

def test_multi_agent_orchestrator_success_workflow():
    """Verifies full end-to-end multi-agent orchestration workflow."""
    orchestrator = create_orchestrator(provider_name="mock")
    assert len(orchestrator.list_registered_agents()) == 5

    task = AgentTask(
        description="Investigate failing integration test in AutoOps pipeline",
        context_hints={
            "pytest_output": "FAILED tests/test_integration.py::test_flow - TypeError: unexpected argument",
            "execution_logs": "ERROR: pipeline failed with TypeError",
            "source_code": "def process(item: dict): pass",
        },
    )

    result: CollaborationResult = orchestrator.orchestrate(task=task)

    assert result.status == "success"
    assert result.is_simulated is True
    assert result.total_messages >= 10
    assert result.report is not None
    assert result.report.task_id == task.task_id
    assert result.report.root_cause_analysis is not None
    assert "root_cause" in result.report.root_cause_analysis
    assert result.report.verification_strategy != ""

    # Check Markdown report rendering
    md = result.report.to_markdown()
    assert "# AutoOps Engineering Investigation Report" in md
    assert "Executive Summary" in md
    assert "Root Cause Analysis" in md


def test_multi_agent_orchestrator_dependency_failure_isolation():
    """Verifies that when a prerequisite subtask fails, downstream tasks are BLOCKED."""
    orchestrator = create_orchestrator(provider_name="mock")

    task = AgentTask(description="Test dependency failure handling")

    # Custom subtasks: Subtask 1 fails deliberately, Subtask 2 depends on 1
    class FailingTestingAgent(SpecializedAgent):
        def _process_subtask(self, subtask, scoped_context):
            raise RuntimeError("Deliberate simulated test runner crash")

    failing_agent = FailingTestingAgent(
        identity=TestingAgent().identity,
        provider_manager=orchestrator.coordinator.provider_manager,
    )
    orchestrator.register_agent(failing_agent)

    subtask_1 = SubTask(
        subtask_id="st_fail",
        title="Failing Test Subtask",
        description="Will raise RuntimeError",
        assigned_role=AgentRole.TESTING_ENGINEER,
    )
    subtask_2 = SubTask(
        subtask_id="st_blocked",
        title="Downstream Subtask",
        description="Depends on st_fail",
        assigned_role=AgentRole.DEBUGGER,
        dependencies=["st_fail"],
    )

    result = orchestrator.orchestrate(task=task, subtasks=[subtask_1, subtask_2])

    assert result.status == "partial_failure"
    st1_status = result.context["subtasks"][0]["status"]
    st2_status = result.context["subtasks"][1]["status"]

    assert st1_status == "failed"
    assert st2_status == "blocked"
    assert "Blocked due to failure of prerequisite" in result.context["subtasks"][1]["error"]


# =====================================================================
# 5. Backward Compatibility (Phases 8.1 & 8.2)
# =====================================================================

def test_backward_compatibility_planning_agent():
    """Verifies Phase 8.1 create_planning_agent still functions perfectly."""
    agent = create_planning_agent(provider_name="mock")
    task = AgentTask(description="Refactor database adapter module")
    response = agent.execute(task)
    assert response.state.value == "completed"
    assert response.plan is not None
    assert len(response.plan.steps) >= 3


def test_backward_compatibility_tool_planning_agent():
    """Verifies Phase 8.2 create_tool_planning_agent still functions perfectly."""
    agent = create_tool_planning_agent(provider_name="mock")
    task = AgentTask(description="Diagnose test failure and inspect metadata")
    response = agent.execute(task)
    assert response.state.value == "completed"
    assert response.plan is not None
