"""test_agents_core.py - Unit & Integration Tests for Agent Core Architecture.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Verifies:
1. Agent identity, roles, capabilities, and configuration serialization.
2. Task creation, constraints, validation, and priority.
3. Lifecycle state machine transitions, invalid transition prevention, and audit history.
4. Agent context evidence accumulation, prompt building, and token estimation.
5. BaseAgent initialization, cancellation, and safety boundary enforcement.
"""

import time
import pytest

from agents.core.identity import AgentRole, AgentIdentity, AgentConfig
from agents.core.lifecycle import (
    AgentState,
    InvalidStateTransitionError,
    StateTransitionRecord,
    AgentLifecycleManager,
)
from agents.core.task import (
    TaskPriority,
    TaskConstraint,
    AgentTask,
    AgentExecutionRecord,
    AgentResponse,
)
from agents.core.context import AgentContext
from agents.core.base import BaseAgent, AgentSafetyError


# ==============================================================================
# 1. Identity & Configuration Tests
# ==============================================================================

def test_agent_identity_and_serialization():
    """Verify AgentIdentity creation and dictionary roundtrip."""
    identity = AgentIdentity(
        name="TestPlanner",
        role=AgentRole.PLANNER,
        description="Test engineering planner.",
        capabilities=["task_planning", "verification"],
    )

    assert identity.name == "TestPlanner"
    assert identity.role == AgentRole.PLANNER
    assert identity.agent_id.startswith("agent_")
    assert "task_planning" in identity.capabilities

    d = identity.to_dict()
    assert d["name"] == "TestPlanner"
    assert d["role"] == "planner"

    reconstructed = AgentIdentity.from_dict(d)
    assert reconstructed.agent_id == identity.agent_id
    assert reconstructed.role == AgentRole.PLANNER
    assert reconstructed.name == identity.name


def test_agent_config_defaults_and_roundtrip():
    """Verify AgentConfig defaults and dictionary serialization."""
    cfg = AgentConfig(
        max_context_tokens=8192,
        temperature=0.1,
        provider_name="gemini",
        model_name="gemini-2.5-flash",
    )
    assert cfg.max_context_tokens == 8192
    assert cfg.temperature == 0.1
    assert cfg.provider_name == "gemini"

    data = cfg.to_dict()
    reconstructed = AgentConfig.from_dict(data)
    assert reconstructed.max_context_tokens == 8192
    assert reconstructed.temperature == 0.1
    assert reconstructed.provider_name == "gemini"
    assert reconstructed.model_name == "gemini-2.5-flash"


# ==============================================================================
# 2. Task & Constraint Tests
# ==============================================================================

def test_task_creation_and_validation():
    """Verify AgentTask creation, constraints, and validation."""
    task = AgentTask.create(
        description="Investigate Redis connection timeout in test suite",
        objective="Pinpoint port mismatch in test config",
        constraints=["Preserve existing test baseline", "Do not modify port 6379"],
        priority=TaskPriority.HIGH,
        context_hints={"error": "ConnectionRefusedError"},
    )

    assert task.task_id.startswith("task_")
    assert task.priority == TaskPriority.HIGH
    assert len(task.constraints) == 2
    assert task.constraints[0].is_hard is True
    assert task.context_hints["error"] == "ConnectionRefusedError"

    # Validation: empty description must raise ValueError
    with pytest.raises(ValueError):
        AgentTask(description="   ")


def test_task_serialization_roundtrip():
    """Verify AgentTask serialization to dictionary."""
    task = AgentTask.create(
        description="Perform log analysis on test.log",
        priority=TaskPriority.CRITICAL,
    )
    data = task.to_dict()
    assert data["task_id"] == task.task_id
    assert data["description"] == task.description
    assert data["priority"] == "critical"


# ==============================================================================
# 3. Lifecycle State Machine Tests
# ==============================================================================

def test_lifecycle_valid_transitions():
    """Verify the standard lifecycle progression: CREATED -> INITIALIZED -> RUNNING -> COMPLETED."""
    mgr = AgentLifecycleManager(initial_state=AgentState.CREATED)
    assert mgr.state == AgentState.CREATED
    assert not mgr.is_terminal()
    assert not mgr.is_active()

    # CREATED -> INITIALIZED
    mgr.transition_to(AgentState.INITIALIZED, reason="Init")
    assert mgr.state == AgentState.INITIALIZED

    # INITIALIZED -> RUNNING
    mgr.transition_to(AgentState.RUNNING, reason="Start")
    assert mgr.state == AgentState.RUNNING
    assert mgr.is_active()

    # RUNNING -> COMPLETED
    mgr.transition_to(AgentState.COMPLETED, reason="Done")
    assert mgr.state == AgentState.COMPLETED
    assert mgr.is_terminal()
    assert not mgr.is_active()

    # Verify transition history audit log
    history = mgr.history
    assert len(history) == 3
    assert history[0].from_state == AgentState.CREATED
    assert history[0].to_state == AgentState.INITIALIZED
    assert history[1].from_state == AgentState.INITIALIZED
    assert history[1].to_state == AgentState.RUNNING
    assert history[2].from_state == AgentState.RUNNING
    assert history[2].to_state == AgentState.COMPLETED


def test_lifecycle_waiting_and_reset():
    """Verify RUNNING -> WAITING -> RUNNING and COMPLETED -> INITIALIZED (reset)."""
    mgr = AgentLifecycleManager(initial_state=AgentState.INITIALIZED)
    mgr.transition_to(AgentState.RUNNING)
    mgr.transition_to(AgentState.WAITING, reason="Waiting for sub-task")
    assert mgr.state == AgentState.WAITING
    assert mgr.is_active()

    mgr.transition_to(AgentState.RUNNING, reason="Resuming")
    mgr.transition_to(AgentState.COMPLETED, reason="Completed")

    # Reset back to INITIALIZED
    mgr.reset()
    assert mgr.state == AgentState.INITIALIZED


def test_lifecycle_invalid_transitions_rejected():
    """Verify illegal transitions raise InvalidStateTransitionError."""
    mgr = AgentLifecycleManager(initial_state=AgentState.CREATED)

    # Cannot transition directly from CREATED to RUNNING
    with pytest.raises(InvalidStateTransitionError) as exc_info:
        mgr.transition_to(AgentState.RUNNING)
    assert "Cannot transition agent state from 'created' to 'running'" in str(exc_info.value)

    # Cannot transition from CREATED to COMPLETED
    with pytest.raises(InvalidStateTransitionError):
        mgr.transition_to(AgentState.COMPLETED)

    # Initialize
    mgr.transition_to(AgentState.INITIALIZED)

    # Cannot transition from INITIALIZED to WAITING directly
    with pytest.raises(InvalidStateTransitionError):
        mgr.transition_to(AgentState.WAITING)


def test_lifecycle_cancellation_from_any_active_state():
    """Verify agents can be cancelled from CREATED, INITIALIZED, RUNNING, or WAITING."""
    for start_state in [AgentState.CREATED, AgentState.INITIALIZED, AgentState.RUNNING, AgentState.WAITING]:
        mgr = AgentLifecycleManager(initial_state=AgentState.CREATED)
        if start_state == AgentState.INITIALIZED:
            mgr.transition_to(AgentState.INITIALIZED)
        elif start_state == AgentState.RUNNING:
            mgr.transition_to(AgentState.INITIALIZED)
            mgr.transition_to(AgentState.RUNNING)
        elif start_state == AgentState.WAITING:
            mgr.transition_to(AgentState.INITIALIZED)
            mgr.transition_to(AgentState.RUNNING)
            mgr.transition_to(AgentState.WAITING)

        mgr.transition_to(AgentState.CANCELLED, reason="Cancelled")
        assert mgr.state == AgentState.CANCELLED
        assert mgr.is_terminal()


# ==============================================================================
# 4. Context Management Tests
# ==============================================================================

def test_agent_context_evidence_and_token_estimation():
    """Verify context evidence accumulation and token budget estimation."""
    ctx = AgentContext(max_context_tokens=2048)
    task = AgentTask.create(
        description="Investigate memory leak in test suite",
        objective="Find unfreed vector buffers",
        constraints=["Preserve leak detection tests"],
    )
    ctx.set_task(task)

    # Add evidence
    ctx.add_evidence(
        key="memory_profile",
        content="Buffer allocated at line 42 not freed",
        source="rag/memory_store.py",
    )

    blocks = ctx.get_evidence_blocks()
    assert len(blocks) == 1
    assert '<evidence_artifact id="memory_profile"' in blocks[0]
    assert "Buffer allocated at line 42" in blocks[0]

    # Verify token estimation runs without error
    tokens = ctx.get_token_count()
    assert tokens > 0

    # Add conversation turns
    ctx.add_assistant_turn("I have identified the unfreed buffer.")
    assert ctx.get_token_count() > tokens

    # Clear context
    ctx.clear()
    assert ctx.task is None
    assert len(ctx.evidence) == 0
    # Empty conversation messages have base framing overhead <= 3 tokens
    assert ctx.get_token_count() <= 3


# ==============================================================================
# 5. BaseAgent & Safety Tests
# ==============================================================================

def test_base_agent_initialization_and_safety():
    """Verify BaseAgent initializes lifecycle and enforces Phase 8.1 safety boundaries."""
    class DummyAgent(BaseAgent):
        def execute(self, task: AgentTask) -> AgentResponse:
            if self.lifecycle.state == AgentState.CREATED:
                self.lifecycle.transition_to(AgentState.INITIALIZED)
            self.lifecycle.transition_to(AgentState.RUNNING)
            self.lifecycle.transition_to(AgentState.COMPLETED)
            return AgentResponse(
                task_id=task.task_id,
                agent_id=self.agent_id,
                state=self.state,
                summary="Dummy execution success",
            )

    identity = AgentIdentity(
        name="SafetyGuardAgent",
        role=AgentRole.GENERAL_ENGINEER,
        description="Tests safety boundaries.",
    )
    agent = DummyAgent(identity=identity)

    assert agent.state == AgentState.CREATED
    agent.initialize()
    assert agent.state == AgentState.INITIALIZED

    # Safety boundary verification does not raise in normal planning
    agent.verify_safety_boundaries()

    task = AgentTask.create("Safe read-only task")
    resp = agent.execute(task)
    assert resp.is_success is True
    assert resp.state == AgentState.COMPLETED
