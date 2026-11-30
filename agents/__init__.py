"""agents - Autonomous Engineering Agent Subsystem.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Provides:
- Core Agent Architecture: Identity, Lifecycle, Task, Context, BaseAgent.
- Engineering Planning: ExecutionStep, EngineeringPlan, EngineeringPlanningAgent.
- Factory Functions: create_planning_agent.
- Mock Providers: DeterministicAgentMockProvider.
"""

from .core.identity import AgentRole, AgentIdentity, AgentConfig
from .core.lifecycle import (
    AgentState,
    InvalidStateTransitionError,
    StateTransitionRecord,
    AgentLifecycleManager,
)
from .core.task import (
    TaskPriority,
    TaskConstraint,
    AgentTask,
    AgentExecutionRecord,
    AgentResponse,
)
from .core.context import AgentContext
from .core.base import BaseAgent, AgentSafetyError
from .planning.models import ExecutionStep, EngineeringPlan
from .planning.prompts import AgentPlanningPromptBuilder
from .planning.planner import EngineeringPlanningAgent
from .mock_provider import DeterministicAgentMockProvider
from .factory import create_planning_agent, create_tool_planning_agent, create_orchestrator
from .collaboration.messages import (
    MessageType,
    AgentMessage,
    MessageBus,
    MessageValidationError,
)
from .collaboration.context import (
    SubTaskStatus,
    SubTask,
    SharedCollaborationContext,
)
from .collaboration.report import (
    EngineeringInvestigationReport,
    CollaborationResult,
)
from .collaboration.orchestrator import (
    MultiAgentOrchestrator,
    MultiAgentOrchestrationError,
)
from .specialized.base import SpecializedAgent
from .specialized.coordinator import CoordinatorAgent
from .specialized.testing import TestingAgent
from .specialized.log_analysis import LogAnalysisAgent
from .specialized.code_analysis import CodeAnalysisAgent
from .specialized.debugging import DebuggingAgent
from .safety.redaction import redact_secrets, contains_secrets
from .safety.audit import AuditEventType, AuditEvent, AuditLogger
from .safety.approvals import (
    ActionType,
    ApprovalStatus,
    RiskLevel,
    ApprovalError,
    ApprovalExpiredError,
    ApprovalRejectedError,
    ApprovalRequest,
    HumanApprovalManager,
)
from .workspace.workspace import (
    AuthorizedWorkspace,
    UnauthorizedWorkspaceAccessError,
    FileSizeLimitExceededError,
)
from .workspace.command_runner import (
    ControlledCommandRunner,
    CommandExecutionResult,
    CommandSecurityViolation,
)
from .workspace.patcher import (
    SafePatcher,
    ProposedPatch,
    PatchApplicationResult,
    PatchApplicationError,
    BackupRecord,
)
from .workflows.engineering_workflow import (
    WorkflowStage,
    WorkflowStatus,
    WorkflowResult,
    EndToEndEngineeringWorkflow,
)
from .factory import (
    create_planning_agent,
    create_tool_planning_agent,
    create_orchestrator,
    create_engineering_workflow,
)
from .tools.base import (
    AgentTool,
    ToolParameter,
    ToolError,
    ToolRegistrationError,
    ToolAlreadyRegisteredError,
    ToolNotFoundError,
    ToolArgumentError,
    ToolExecutionError,
)
from .tools.registry import AgentToolRegistry
from .tools.execution import (
    ControlledToolExecutor,
    ToolExecutionStatus,
    ToolExecutionResult,
)
from .tools.builtin import (
    analyze_pytest_failure,
    search_evidence,
    summarize_test_failures,
    inspect_project_metadata,
    create_default_engineering_tools,
)
from .tools.agent import ToolAwarePlanningAgent

__all__ = [
    # Core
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
    # Planning
    "ExecutionStep",
    "EngineeringPlan",
    "AgentPlanningPromptBuilder",
    "EngineeringPlanningAgent",
    # Tools & Function Calling (Phase 8.2)
    "AgentTool",
    "ToolParameter",
    "ToolError",
    "ToolRegistrationError",
    "ToolAlreadyRegisteredError",
    "ToolNotFoundError",
    "ToolArgumentError",
    "ToolExecutionError",
    "AgentToolRegistry",
    "ControlledToolExecutor",
    "ToolExecutionStatus",
    "ToolExecutionResult",
    "analyze_pytest_failure",
    "search_evidence",
    "summarize_test_failures",
    "inspect_project_metadata",
    "create_default_engineering_tools",
    "ToolAwarePlanningAgent",
    # Factory & Mock
    "DeterministicAgentMockProvider",
    "create_planning_agent",
    "create_tool_planning_agent",
    # Phase 8.4: Workspace Automation, Safety & End-to-End Workflow
    "redact_secrets",
    "contains_secrets",
    "AuditEventType",
    "AuditEvent",
    "AuditLogger",
    "ActionType",
    "ApprovalStatus",
    "RiskLevel",
    "ApprovalError",
    "ApprovalExpiredError",
    "ApprovalRejectedError",
    "ApprovalRequest",
    "HumanApprovalManager",
    "AuthorizedWorkspace",
    "UnauthorizedWorkspaceAccessError",
    "FileSizeLimitExceededError",
    "ControlledCommandRunner",
    "CommandExecutionResult",
    "CommandSecurityViolation",
    "SafePatcher",
    "ProposedPatch",
    "PatchApplicationResult",
    "PatchApplicationError",
    "BackupRecord",
    "WorkflowStage",
    "WorkflowStatus",
    "WorkflowResult",
    "EndToEndEngineeringWorkflow",
    "create_orchestrator",
    "create_engineering_workflow",
    # Collaboration & Multi-Agent (Phase 8.3)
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
    "SpecializedAgent",
    "CoordinatorAgent",
    "TestingAgent",
    "LogAnalysisAgent",
    "CodeAnalysisAgent",
    "DebuggingAgent",
]
