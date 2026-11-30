"""identity.py - Agent Identity, Roles, and Configuration.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Provides:
- AgentRole: Standardized engineering agent roles.
- AgentIdentity: Immutable identity, metadata, and capability registry.
- AgentConfig: Runtime operational settings (tokens, temperature, timeouts, safety).
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import enum
import time
import uuid


class AgentRole(str, enum.Enum):
    """Standardized roles for AutoOps engineering agents."""
    PLANNER = "planner"
    GENERAL_ENGINEER = "general_engineer"
    LOG_INVESTIGATOR = "log_investigator"
    TEST_DEBUGGER = "test_debugger"
    TESTING_ENGINEER = "testing_engineer"
    CODE_ANALYST = "code_analyst"
    DEBUGGER = "debugger"
    PERFORMANCE_INVESTIGATOR = "performance_investigator"
    COORDINATOR = "coordinator"


@dataclass
class AgentIdentity:
    """
    Immutable identity and capability profile for an AutoOps agent.
    """
    name: str
    role: AgentRole
    description: str
    agent_id: str = field(default_factory=lambda: f"agent_{uuid.uuid4().hex[:8]}")
    capabilities: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes identity to dictionary."""
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "role": self.role.value if isinstance(self.role, AgentRole) else str(self.role),
            "description": self.description,
            "capabilities": list(self.capabilities),
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentIdentity":
        """Instantiates AgentIdentity from dictionary."""
        role_val = data.get("role", AgentRole.GENERAL_ENGINEER.value)
        try:
            role = AgentRole(role_val)
        except ValueError:
            role = AgentRole.GENERAL_ENGINEER

        return cls(
            agent_id=data.get("agent_id", f"agent_{uuid.uuid4().hex[:8]}"),
            name=data.get("name", "AutoOpsAgent"),
            role=role,
            description=data.get("description", ""),
            capabilities=data.get("capabilities", []),
            created_at=data.get("created_at", time.time()),
            metadata=data.get("metadata", {}),
        )


@dataclass
class AgentConfig:
    """
    Operational configuration and safety parameters for agent execution.
    """
    max_context_tokens: int = 4096
    temperature: float = 0.2
    timeout_seconds: float = 60.0
    max_planning_steps: int = 10
    max_tool_calls_per_task: int = 10
    provider_name: Optional[str] = None
    model_name: Optional[str] = None
    allow_simulated_fallback: bool = False
    system_prompt_override: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes configuration to dictionary."""
        return {
            "max_context_tokens": self.max_context_tokens,
            "temperature": self.temperature,
            "timeout_seconds": self.timeout_seconds,
            "max_planning_steps": self.max_planning_steps,
            "max_tool_calls_per_task": self.max_tool_calls_per_task,
            "provider_name": self.provider_name,
            "model_name": self.model_name,
            "allow_simulated_fallback": self.allow_simulated_fallback,
            "system_prompt_override": self.system_prompt_override,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentConfig":
        """Reconstructs AgentConfig from dictionary."""
        return cls(
            max_context_tokens=data.get("max_context_tokens", 4096),
            temperature=data.get("temperature", 0.2),
            timeout_seconds=data.get("timeout_seconds", 60.0),
            max_planning_steps=data.get("max_planning_steps", 10),
            max_tool_calls_per_task=data.get("max_tool_calls_per_task", 10),
            provider_name=data.get("provider_name"),
            model_name=data.get("model_name"),
            allow_simulated_fallback=data.get("allow_simulated_fallback", False),
            system_prompt_override=data.get("system_prompt_override"),
            metadata=data.get("metadata", {}),
        )
