"""llm.tools - Safe Function Calling, Tool Registration, and Human Approval Framework.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- Schemas: ToolParameter, ToolDefinition, ToolCallRequest, ToolCallResult, ToolExecutionStatus.
- Registry: ToolRegistry, ToolRegistrationError, ToolAlreadyRegisteredError, ToolNotFoundError, ToolArgumentError.
- Approval: ApprovalStatus, ApprovalRecord, ApprovalManager, ApprovalRequiredError, ApprovalDeniedError.
- Executor: ToolExecutor.
"""

from .tool_schemas import (
    ToolParameter,
    ToolDefinition,
    ToolCallRequest,
    ToolCallResult,
    ToolExecutionStatus,
)

from .tool_registry import (
    ToolRegistry,
    ToolRegistrationError,
    ToolAlreadyRegisteredError,
    ToolNotFoundError,
    ToolArgumentError,
)

from .approval import (
    ApprovalStatus,
    ApprovalRecord,
    ApprovalManager,
    ApprovalRequiredError,
    ApprovalDeniedError,
)

from .tool_executor import (
    ToolExecutor,
)

__all__ = [
    "ToolParameter",
    "ToolDefinition",
    "ToolCallRequest",
    "ToolCallResult",
    "ToolExecutionStatus",
    "ToolRegistry",
    "ToolRegistrationError",
    "ToolAlreadyRegisteredError",
    "ToolNotFoundError",
    "ToolArgumentError",
    "ApprovalStatus",
    "ApprovalRecord",
    "ApprovalManager",
    "ApprovalRequiredError",
    "ApprovalDeniedError",
    "ToolExecutor",
]
