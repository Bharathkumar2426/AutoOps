"""agents.tools - AutoOps Agent Tools, Registry, Execution, and Function Calling.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.2)

Exports:
- AgentTool: Tool definition contract.
- ToolParameter: Tool parameter specification.
- ToolError, ToolRegistrationError, ToolAlreadyRegisteredError, ToolNotFoundError, ToolArgumentError, ToolExecutionError.
- AgentToolRegistry: Thread-safe central registry for engineering tools.
- ControlledToolExecutor: Controlled, safe execution engine.
- ToolExecutionStatus: Execution status enum.
- ToolExecutionResult: Telemetry and output record.
- create_default_engineering_tools: Factory creating standard tools.
- ToolAwarePlanningAgent: Intelligent agent integrating tools and function calling.
"""

from .base import (
    AgentTool,
    ToolParameter,
    ToolError,
    ToolRegistrationError,
    ToolAlreadyRegisteredError,
    ToolNotFoundError,
    ToolArgumentError,
    ToolExecutionError,
)
from .registry import AgentToolRegistry
from .execution import (
    ControlledToolExecutor,
    ToolExecutionStatus,
    ToolExecutionResult,
)
from .builtin import (
    analyze_pytest_failure,
    search_evidence,
    summarize_test_failures,
    inspect_project_metadata,
    create_default_engineering_tools,
)
from .agent import ToolAwarePlanningAgent

__all__ = [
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
]
