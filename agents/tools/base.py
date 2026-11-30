"""base.py - Core Agent Tool Definition, Parameter Schemas, and Exceptions.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.2)

Provides:
- AgentTool: Provider-neutral definition of an approved engineering tool.
- ToolParameter: Specification of individual parameter types, constraints, and descriptions.
- ToolRegistrationError, ToolAlreadyRegisteredError, ToolNotFoundError, ToolArgumentError, ToolExecutionError.
"""

from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
import inspect
import re


# ==============================================================================
# 1. Tool Exceptions
# ==============================================================================

class ToolError(Exception):
    """Base exception for all agent tool-related errors."""
    pass


class ToolRegistrationError(ToolError, ValueError):
    """Raised when an invalid tool is registered."""
    pass


class ToolAlreadyRegisteredError(ToolRegistrationError):
    """Raised when registering a tool whose name already exists."""
    pass


class ToolNotFoundError(ToolError, KeyError):
    """Raised when an unregistered tool is requested."""
    pass


class ToolArgumentError(ToolError, ValueError):
    """Raised when tool arguments fail validation rules."""
    def __init__(self, message: str, tool_name: str, invalid_args: Optional[Dict[str, Any]] = None):
        super().__init__(f"Tool '{tool_name}' argument error: {message}")
        self.tool_name = tool_name
        self.invalid_args = invalid_args or {}


class ToolExecutionError(ToolError):
    """Raised when a tool encounters an unhandled exception during execution."""
    def __init__(self, message: str, tool_name: str, original_error: Optional[Exception] = None):
        super().__init__(f"Tool '{tool_name}' execution failed: {message}")
        self.tool_name = tool_name
        self.original_error = original_error


# ==============================================================================
# 2. Tool Parameter & Definition
# ==============================================================================

@dataclass
class ToolParameter:
    """
    Specification of a single parameter accepted by an AgentTool.
    """
    name: str
    type: str  # "string", "integer", "number", "boolean", "array", "object"
    description: str
    required: bool = True
    default: Optional[Any] = None
    enum_values: Optional[List[Any]] = None

    def __post_init__(self):
        self.type = self.type.strip().lower()
        valid_types = {"string", "integer", "number", "boolean", "array", "object"}
        if self.type not in valid_types:
            raise ToolRegistrationError(
                f"Invalid parameter type '{self.type}'. Must be one of: {sorted(list(valid_types))}"
            )

    def to_json_schema(self) -> Dict[str, Any]:
        """Converts parameter into JSON schema property representation."""
        type_map = {
            "string": "STRING",
            "integer": "INTEGER",
            "number": "NUMBER",
            "boolean": "BOOLEAN",
            "array": "ARRAY",
            "object": "OBJECT",
        }
        schema: Dict[str, Any] = {
            "type": type_map.get(self.type, "STRING"),
            "description": self.description,
        }
        if self.enum_values:
            schema["enum"] = self.enum_values
        if self.default is not None:
            schema["default"] = self.default
        return schema


@dataclass
class AgentTool:
    """
    Provider-neutral definition of an approved AutoOps engineering tool.
    
    Guarantees:
    - Unique canonical name conforming to safe identifier syntax.
    - Explicit description explaining tool purpose and requirements.
    - Parameter validation against defined schemas before invocation.
    - Controlled execution wrapper.
    """
    name: str
    description: str
    func: Callable[..., Any]
    parameters: Dict[str, ToolParameter] = field(default_factory=dict)
    category: str = "general"
    allow_extra_args: bool = False
    requires_approval: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ToolRegistrationError("Tool name cannot be empty.")
        
        # Enforce valid identifier name: lowercase alphanumeric and underscores
        norm_name = self.name.strip().lower()
        if not re.match(r"^[a-z][a-z0-9_]{1,63}$", norm_name):
            raise ToolRegistrationError(
                f"Invalid tool name '{self.name}'. Must start with a letter, use lowercase letters, numbers, or underscores, length 2-64."
            )
        self.name = norm_name

        if not self.description or not self.description.strip():
            raise ToolRegistrationError(f"Tool '{self.name}' must have a non-empty description.")

        if not callable(self.func):
            raise ToolRegistrationError(f"Tool '{self.name}' func must be a callable.")

    def to_function_declaration(self) -> Dict[str, Any]:
        """
        Formats tool into provider-neutral FunctionDeclaration dict
        compatible with Gemini and standard function calling APIs.
        """
        properties: Dict[str, Any] = {}
        required: List[str] = []

        for p_name, param in self.parameters.items():
            properties[p_name] = param.to_json_schema()
            if param.required:
                required.append(p_name)

        parameters_schema: Dict[str, Any] = {
            "type": "OBJECT",
            "properties": properties,
        }
        if required:
            parameters_schema["required"] = required

        return {
            "name": self.name,
            "description": self.description,
            "parameters": parameters_schema,
        }

    def validate_arguments(self, raw_args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Validates raw arguments against parameter definitions:
        1. Checks unexpected parameters (unless allow_extra_args is True).
        2. Validates missing required parameters.
        3. Validates and enforces basic parameter types.
        4. Populates default values for optional parameters.
        5. Validates enum value constraints.
        """
        args = (raw_args or {}).copy()
        validated: Dict[str, Any] = {}

        # 1. Unexpected parameters
        if not self.allow_extra_args:
            unexpected = set(args.keys()) - set(self.parameters.keys())
            if unexpected:
                raise ToolArgumentError(
                    f"Unexpected arguments provided: {sorted(list(unexpected))}. "
                    f"Permitted arguments: {sorted(list(self.parameters.keys()))}",
                    tool_name=self.name,
                    invalid_args=args,
                )

        # 2. Validate declared parameters
        for param_name, param in self.parameters.items():
            if param_name not in args or args[param_name] is None:
                if param.required:
                    raise ToolArgumentError(
                        f"Missing required argument '{param_name}'",
                        tool_name=self.name,
                        invalid_args=args,
                    )
                else:
                    validated[param_name] = param.default
            else:
                val = args[param_name]
                # Type checks
                if param.type == "string" and not isinstance(val, str):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected string, got {type(val).__name__}",
                        tool_name=self.name,
                        invalid_args=args,
                    )
                elif param.type == "integer" and (not isinstance(val, int) or isinstance(val, bool)):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected integer, got {type(val).__name__}",
                        tool_name=self.name,
                        invalid_args=args,
                    )
                elif param.type == "number" and not isinstance(val, (int, float)):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected number, got {type(val).__name__}",
                        tool_name=self.name,
                        invalid_args=args,
                    )
                elif param.type == "boolean" and not isinstance(val, bool):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected boolean, got {type(val).__name__}",
                        tool_name=self.name,
                        invalid_args=args,
                    )
                elif param.type == "array" and not isinstance(val, list):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected list, got {type(val).__name__}",
                        tool_name=self.name,
                        invalid_args=args,
                    )
                elif param.type == "object" and not isinstance(val, dict):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected dict, got {type(val).__name__}",
                        tool_name=self.name,
                        invalid_args=args,
                    )

                # Enum values check
                if param.enum_values is not None and val not in param.enum_values:
                    raise ToolArgumentError(
                        f"Argument '{param_name}' value '{val}' not in permitted choices: {param.enum_values}",
                        tool_name=self.name,
                        invalid_args=args,
                    )

                validated[param_name] = val

        # 3. Include extra args if permitted
        if self.allow_extra_args:
            for k, v in args.items():
                if k not in validated:
                    validated[k] = v

        return validated

    def execute(self, **kwargs: Any) -> Any:
        """
        Executes the tool function with validated arguments.
        """
        validated_args = self.validate_arguments(kwargs)
        try:
            return self.func(**validated_args)
        except Exception as exc:
            raise ToolExecutionError(str(exc), tool_name=self.name, original_error=exc)
