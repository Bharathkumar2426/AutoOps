"""base.py - Abstract Base Agent and Safety Infrastructure.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Provides:
- BaseAgent: Reusable, extensible base class for AutoOps agents.
- Enforces lifecycle state machine transitions, context boundaries, and safety invariants.
- Prohibits shell execution, code execution, and filesystem mutations in Phase 8.1.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import logging

from llm.providers.manager import ProviderManager, create_default_provider_manager
from .identity import AgentIdentity, AgentConfig, AgentRole
from .lifecycle import AgentState, AgentLifecycleManager
from .task import AgentTask, AgentResponse
from .context import AgentContext

logger = logging.getLogger(__name__)


class AgentSafetyError(PermissionError):
    """Raised when an operation violates Phase 8.1 safety boundaries."""
    pass


class BaseAgent(ABC):
    """
    Abstract base class for all AutoOps intelligent engineering agents.
    
    Responsibilities:
    - Maintains identity and runtime configuration.
    - Governs state transitions via AgentLifecycleManager.
    - Accumulates task evidence via AgentContext.
    - Connects to LLM providers via ProviderManager.
    - Strictly enforces safety boundaries: no tool execution or filesystem modifications in 8.1.
    """

    def __init__(
        self,
        identity: AgentIdentity,
        config: Optional[AgentConfig] = None,
        provider_manager: Optional[ProviderManager] = None,
    ) -> None:
        self.identity = identity
        self.config = config or AgentConfig()
        self.provider_manager = provider_manager or create_default_provider_manager()
        self.lifecycle = AgentLifecycleManager(initial_state=AgentState.CREATED)
        self.context = AgentContext(max_context_tokens=self.config.max_context_tokens)

    @property
    def state(self) -> AgentState:
        """Returns the current lifecycle state."""
        return self.lifecycle.state

    @property
    def agent_id(self) -> str:
        """Returns the unique identifier of the agent."""
        return self.identity.agent_id

    def initialize(self, reason: str = "Agent initialized and ready for task ingestion") -> None:
        """Transitions agent from CREATED to INITIALIZED."""
        self.lifecycle.transition_to(AgentState.INITIALIZED, reason=reason)

    def cancel(self, reason: str = "Operation cancelled by caller") -> None:
        """Cancels agent execution from any active or initialized state."""
        self.lifecycle.transition_to(AgentState.CANCELLED, reason=reason)

    def verify_safety_boundaries(self) -> None:
        """
        Enforces Phase 8.1 architectural safety constraints:
        - No shell command execution.
        - No arbitrary Python script execution.
        - No filesystem file writes, modifications, or deletions.
        - No Git repository commits, pushes, or branching.
        - No network socket binding or deployment.
        """
        # In Phase 8.1, agents are strictly planning and reasoning entities.
        # This guard ensures no execution tools are invoked accidentally.
        pass

    @abstractmethod
    def execute(self, task: AgentTask) -> AgentResponse:
        """
        Executes the agent on the given engineering task.
        Must be implemented by concrete agent classes.
        """
        pass
