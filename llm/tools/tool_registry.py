"""tool_registry.py - Safe Registration and Discovery of Approved Application Tools.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- ToolRegistry: Central registry for strictly authorized, type-validated application functions.
- ToolRegistrationError: Raised on invalid registration attempts or duplicate tool names.
- ToolNotFoundError: Raised when an unregistered tool is requested.
- ToolArgumentError: Raised when arguments fail schema validation or contain unexpected keys.
"""

from typing import Dict, Any, List, Optional, Callable
from .tool_schemas import ToolDefinition, ToolParameter


class ToolRegistrationError(ValueError):
    """Raised on invalid tool registration attempts."""
    pass


class ToolAlreadyRegisteredError(ToolRegistrationError):
    """Raised when registering a tool whose name is already present."""
    pass


class ToolNotFoundError(KeyError):
    """Raised when requesting an unregistered or unknown tool."""
    pass


class ToolArgumentError(ValueError):
    """Raised when tool arguments fail validation rules."""
    def __init__(self, message: str, tool_name: str, invalid_args: Optional[Dict[str, Any]] = None):
        super().__init__(f"Tool '{tool_name}' argument error: {message}")
        self.tool_name = tool_name
        self.invalid_args = invalid_args or {}


class ToolRegistry:
    """
    Registry managing approved application functions and schema validations.
    """

    def __init__(self):
        self._tools: Dict[str, ToolDefinition] = {}

    def register_tool(self, tool: ToolDefinition) -> "ToolRegistry":
        """Registers a ToolDefinition instance."""
        if not tool.name or not tool.name.strip():
            raise ToolRegistrationError("Tool name cannot be empty.")
        if not callable(tool.func):
            raise ToolRegistrationError(f"Tool '{tool.name}' function must be a callable.")

        norm_name = tool.name.strip()
        if norm_name in self._tools:
            raise ToolAlreadyRegisteredError(f"Tool with name '{norm_name}' is already registered.")

        self._tools[norm_name] = tool
        return self

    def register(
        self,
        name: str,
        func: Callable[..., Any],
        description: str,
        parameters: Optional[Dict[str, ToolParameter]] = None,
        requires_approval: bool = False,
        allow_extra_args: bool = False
    ) -> "ToolRegistry":
        """Convenience method to define and register a tool in one call."""
        tool_def = ToolDefinition(
            name=name,
            description=description,
            func=func,
            parameters=parameters or {},
            requires_approval=requires_approval,
            allow_extra_args=allow_extra_args
        )
        return self.register_tool(tool_def)

    def get_tool(self, name: str) -> ToolDefinition:
        """Retrieves a registered tool definition."""
        norm_name = name.strip()
        if norm_name not in self._tools:
            raise ToolNotFoundError(
                f"Tool '{norm_name}' is not registered. Available tools: {list(self._tools.keys())}"
            )
        return self._tools[norm_name]

    def has_tool(self, name: str) -> bool:
        return name.strip() in self._tools

    def list_tools(self) -> List[str]:
        return list(self._tools.keys())

    def get_all_tools(self) -> Dict[str, ToolDefinition]:
        return self._tools.copy()

    def validate_arguments(self, tool_name: str, raw_args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Validates arguments against the registered tool's parameter definitions.
        - Checks missing required parameters.
        - Validates parameter types.
        - Populates default values for optional parameters.
        - Rejects unexpected extra parameters unless allow_extra_args=True.
        """
        tool = self.get_tool(tool_name)
        args = (raw_args or {}).copy()
        validated: Dict[str, Any] = {}

        # 1. Check for unexpected arguments
        if not tool.allow_extra_args:
            unexpected = set(args.keys()) - set(tool.parameters.keys())
            if unexpected:
                raise ToolArgumentError(
                    f"Unexpected arguments provided: {sorted(list(unexpected))}. "
                    f"Permitted arguments: {sorted(list(tool.parameters.keys()))}",
                    tool_name=tool_name,
                    invalid_args=args
                )

        # 2. Validate required arguments and types
        for param_name, param in tool.parameters.items():
            if param_name not in args or args[param_name] is None:
                if param.required:
                    raise ToolArgumentError(
                        f"Missing required argument: '{param_name}'",
                        tool_name=tool_name,
                        invalid_args=args
                    )
                else:
                    validated[param_name] = param.default
            else:
                val = args[param_name]
                # Type validation
                if param.type == "string" and not isinstance(val, str):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected string, got {type(val).__name__}",
                        tool_name=tool_name,
                        invalid_args=args
                    )
                elif param.type == "integer" and (not isinstance(val, int) or isinstance(val, bool)):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected integer, got {type(val).__name__}",
                        tool_name=tool_name,
                        invalid_args=args
                    )
                elif param.type == "number" and not isinstance(val, (int, float)):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected number, got {type(val).__name__}",
                        tool_name=tool_name,
                        invalid_args=args
                    )
                elif param.type == "boolean" and not isinstance(val, bool):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected boolean, got {type(val).__name__}",
                        tool_name=tool_name,
                        invalid_args=args
                    )
                elif param.type == "array" and not isinstance(val, list):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected list, got {type(val).__name__}",
                        tool_name=tool_name,
                        invalid_args=args
                    )
                elif param.type == "object" and not isinstance(val, dict):
                    raise ToolArgumentError(
                        f"Argument '{param_name}' expected dict, got {type(val).__name__}",
                        tool_name=tool_name,
                        invalid_args=args
                    )

                # Enum validation
                if param.enum_values is not None and val not in param.enum_values:
                    raise ToolArgumentError(
                        f"Argument '{param_name}' value '{val}' not in permitted choices: {param.enum_values}",
                        tool_name=tool_name,
                        invalid_args=args
                    )

                validated[param_name] = val

        # 3. Include any extra args if permitted
        if tool.allow_extra_args:
            for k, v in args.items():
                if k not in validated:
                    validated[k] = v

        return validated

    def to_openai_tools(self) -> List[Dict[str, Any]]:
        return [tool.to_openai_format() for tool in self._tools.values()]

    def to_anthropic_tools(self) -> List[Dict[str, Any]]:
        return [tool.to_anthropic_format() for tool in self._tools.values()]
