"""tool_schemas.py - Provider-Independent Tool Definitions and Call Contracts.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- ToolParameter: Specification of individual parameter types, constraints, and descriptions.
- ToolDefinition: Provider-neutral definition of an approved application tool.
- ToolCallRequest: LLM request requesting execution of a specific tool with arguments.
- ToolCallResult: Normalized execution result containing telemetry, status, and output.
"""

from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
import enum
import time


class ToolExecutionStatus(str, enum.Enum):
    SUCCESS = "success"
    ERROR = "error"
    APPROVAL_REQUIRED = "approval_required"
    DENIED = "denied"


@dataclass
class ToolParameter:
    """Specification of a tool parameter."""
    name: str
    type: str  # "string", "integer", "number", "boolean", "array", "object"
    description: str
    required: bool = True
    default: Optional[Any] = None
    enum_values: Optional[List[Any]] = None

    def to_json_schema(self) -> Dict[str, Any]:
        schema: Dict[str, Any] = {
            "type": self.type,
            "description": self.description
        }
        if self.enum_values:
            schema["enum"] = self.enum_values
        if self.default is not None:
            schema["default"] = self.default
        return schema


@dataclass
class ToolDefinition:
    """
    Provider-independent definition of an approved application tool.
    Holds function reference, parameter schemas, and security approval flags.
    """
    name: str
    description: str
    func: Callable[..., Any]
    parameters: Dict[str, ToolParameter] = field(default_factory=dict)
    requires_approval: bool = False
    allow_extra_args: bool = False

    def get_parameters_json_schema(self) -> Dict[str, Any]:
        """Converts parameter definitions into standard JSON Schema object."""
        properties: Dict[str, Any] = {}
        required: List[str] = []

        for p_name, param in self.parameters.items():
            properties[p_name] = param.to_json_schema()
            if param.required:
                required.append(p_name)

        schema: Dict[str, Any] = {
            "type": "object",
            "properties": properties,
            "additionalProperties": self.allow_extra_args
        }
        if required:
            schema["required"] = required
        return schema

    def to_openai_format(self) -> Dict[str, Any]:
        """Converts definition into OpenAI function calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.get_parameters_json_schema()
            }
        }

    def to_anthropic_format(self) -> Dict[str, Any]:
        """Converts definition into Anthropic tools format."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.get_parameters_json_schema()
        }


@dataclass
class ToolCallRequest:
    """Incoming request to invoke a specific tool."""
    call_id: str
    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallResult:
    """Normalized output produced by executing a tool call."""
    call_id: str
    tool_name: str
    status: ToolExecutionStatus
    result: Optional[Any] = None
    error: Optional[str] = None
    latency_seconds: Optional[float] = None
    approval_recorded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "latency_seconds": self.latency_seconds,
            "approval_recorded": self.approval_recorded
        }
