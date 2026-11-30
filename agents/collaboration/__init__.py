"""__init__.py - Multi-Agent Collaboration and Orchestration Package.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.3)
"""

from .messages import (
    MessageType,
    AgentMessage,
    MessageBus,
    MessageValidationError,
)
from .context import (
    SubTaskStatus,
    SubTask,
    SharedCollaborationContext,
)
from .report import (
    EngineeringInvestigationReport,
    CollaborationResult,
)
from .orchestrator import (
    MultiAgentOrchestrator,
    MultiAgentOrchestrationError,
)

__all__ = [
    "MessageType",
    "AgentMessage",
    "MessageBus",
    "MessageValidationError",
    "SubTaskStatus",
    "SubTask",
    "SharedCollaborationContext",
    "EngineeringInvestigationReport",
    "CollaborationResult",
    "MultiAgentOrchestrator",
    "MultiAgentOrchestrationError",
]
