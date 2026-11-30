"""lifecycle.py - Agent Execution Lifecycle and State Machine.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Provides:
- AgentState: Canonical execution states.
- InvalidStateTransitionError: Raised when illegal state transitions are attempted.
- StateTransitionRecord: Audit history of state changes with timestamps and reasons.
- AgentLifecycleManager: Robust state machine governing agent execution transitions.
"""

from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass, field
import enum
import time


class AgentState(str, enum.Enum):
    """Canonical execution lifecycle states of an AutoOps agent."""
    CREATED = "created"
    INITIALIZED = "initialized"
    RUNNING = "running"
    WAITING = "waiting"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class InvalidStateTransitionError(Exception):
    """Raised when an invalid state transition is requested."""
    def __init__(self, current_state: AgentState, target_state: AgentState, allowed_states: Set[AgentState], reason: str = ""):
        allowed_str = ", ".join(s.value for s in allowed_states) if allowed_states else "none (terminal state)"
        msg = (
            f"Cannot transition agent state from '{current_state.value}' to '{target_state.value}'. "
            f"Allowed target states: [{allowed_str}]."
        )
        if reason:
            msg += f" (Context: {reason})"
        super().__init__(msg)
        self.current_state = current_state
        self.target_state = target_state
        self.allowed_states = allowed_states
        self.reason = reason


@dataclass
class StateTransitionRecord:
    """Historical audit record of a state transition."""
    from_state: AgentState
    to_state: AgentState
    timestamp: float = field(default_factory=time.time)
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes record to dictionary."""
        return {
            "from_state": self.from_state.value,
            "to_state": self.to_state.value,
            "timestamp": self.timestamp,
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }


class AgentLifecycleManager:
    """
    Finite State Machine governing agent execution transitions.
    
    Transition Rules:
    - CREATED     -> INITIALIZED, CANCELLED
    - INITIALIZED -> RUNNING, CANCELLED
    - RUNNING     -> WAITING, COMPLETED, FAILED, CANCELLED
    - WAITING     -> RUNNING, FAILED, CANCELLED
    - COMPLETED   -> INITIALIZED (reset for new task)
    - FAILED      -> INITIALIZED (reset for retry/new task)
    - CANCELLED   -> INITIALIZED (reset for retry/new task)
    """

    ALLOWED_TRANSITIONS: Dict[AgentState, Set[AgentState]] = {
        AgentState.CREATED: {AgentState.INITIALIZED, AgentState.CANCELLED},
        AgentState.INITIALIZED: {AgentState.RUNNING, AgentState.CANCELLED},
        AgentState.RUNNING: {AgentState.WAITING, AgentState.COMPLETED, AgentState.FAILED, AgentState.CANCELLED},
        AgentState.WAITING: {AgentState.RUNNING, AgentState.FAILED, AgentState.CANCELLED},
        AgentState.COMPLETED: {AgentState.INITIALIZED},
        AgentState.FAILED: {AgentState.INITIALIZED},
        AgentState.CANCELLED: {AgentState.INITIALIZED},
    }

    def __init__(self, initial_state: AgentState = AgentState.CREATED) -> None:
        self._state: AgentState = initial_state
        self._history: List[StateTransitionRecord] = []

    @property
    def state(self) -> AgentState:
        """Returns current agent lifecycle state."""
        return self._state

    @property
    def history(self) -> List[StateTransitionRecord]:
        """Returns the immutable state transition audit history."""
        return list(self._history)

    def transition_to(
        self,
        target_state: AgentState,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> StateTransitionRecord:
        """
        Transitions the agent lifecycle to target_state.
        Raises InvalidStateTransitionError if transition is not permitted.
        """
        allowed = self.ALLOWED_TRANSITIONS.get(self._state, set())
        if target_state not in allowed:
            raise InvalidStateTransitionError(
                current_state=self._state,
                target_state=target_state,
                allowed_states=allowed,
                reason=reason,
            )

        record = StateTransitionRecord(
            from_state=self._state,
            to_state=target_state,
            timestamp=time.time(),
            reason=reason,
            metadata=metadata or {},
        )
        self._history.append(record)
        self._state = target_state
        return record

    def is_terminal(self) -> bool:
        """Returns True if the agent is currently in a terminal state (COMPLETED, FAILED, CANCELLED)."""
        return self._state in {AgentState.COMPLETED, AgentState.FAILED, AgentState.CANCELLED}

    def is_active(self) -> bool:
        """Returns True if the agent is actively executing or waiting."""
        return self._state in {AgentState.RUNNING, AgentState.WAITING}

    def reset(self, reason: str = "Resetting agent for new task execution") -> StateTransitionRecord:
        """Resets terminal agent back to INITIALIZED state."""
        return self.transition_to(AgentState.INITIALIZED, reason=reason)
