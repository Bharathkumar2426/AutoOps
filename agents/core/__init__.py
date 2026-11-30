"""agents.core - Foundational Agent Architecture.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)
"""

from .identity import AgentRole, AgentIdentity, AgentConfig
from .lifecycle import (
    AgentState,
    InvalidStateTransitionError,
    StateTransitionRecord,
    AgentLifecycleManager,
)
from .task import (
    TaskPriority,
    TaskConstraint,
    AgentTask,
    AgentExecutionRecord,
    AgentResponse,
)
from .context import AgentContext
from .base import BaseAgent, AgentSafetyError

__all__ = [
    "AgentRole",
    "AgentIdentity",
    "AgentConfig",
    "AgentState",
    "InvalidStateTransitionError",
    "StateTransitionRecord",
    "AgentLifecycleManager",
    "TaskPriority",
    "TaskConstraint",
    "AgentTask",
    "AgentExecutionRecord",
    "AgentResponse",
    "AgentContext",
    "BaseAgent",
    "AgentSafetyError",
]
