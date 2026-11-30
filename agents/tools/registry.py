"""registry.py - Reusable Tool Registry and Discovery for AutoOps Agents.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.2)

Provides:
- AgentToolRegistry: Thread-safe central registry managing approved engineering tools.
- Prevents duplicate, empty, or invalid registrations.
- Allows agents to discover, inspect, and format available tools for LLM function calling.
"""

from typing import Dict, Any, List, Optional, Callable
import threading

from .base import (
    AgentTool,
    ToolParameter,
    ToolRegistrationError,
    ToolAlreadyRegisteredError,
    ToolNotFoundError,
    ToolArgumentError,
)


class AgentToolRegistry:
    """
    Registry for engineering tools accessible to AutoOps agents.
    
    Guarantees:
    - Thread-safe tool registration, unregistration, and lookup.
    - Strict uniqueness checks to prevent duplicate tool names.
    - Export of tool definitions into Gemini/OpenAI-compatible FunctionDeclarations.
    """

    def __init__(self) -> None:
        self._tools: Dict[str, AgentTool] = {}
        self._lock = threading.RLock()

    def register(self, tool: AgentTool) -> "AgentToolRegistry":
        """
        Registers an AgentTool instance.
        Raises ToolAlreadyRegisteredError if a tool with the same name exists.
        """
        if not isinstance(tool, AgentTool):
            raise ToolRegistrationError(f"Expected AgentTool instance, got {type(tool).__name__}")

        with self._lock:
            norm_name = tool.name.strip().lower()
            if norm_name in self._tools:
                raise ToolAlreadyRegisteredError(
                    f"Tool with name '{norm_name}' is already registered in this registry."
                )
            self._tools[norm_name] = tool
        return self

    def register_callable(
        self,
        name: str,
        func: Callable[..., Any],
        description: str,
        parameters: Optional[Dict[str, ToolParameter]] = None,
        category: str = "general",
        allow_extra_args: bool = False,
    ) -> AgentTool:
        """
        Convenience factory creating and registering an AgentTool in one step.
        """
        tool = AgentTool(
            name=name,
            description=description,
            func=func,
            parameters=parameters or {},
            category=category,
            allow_extra_args=allow_extra_args,
        )
        self.register(tool)
        return tool

    def unregister(self, name: str) -> bool:
        """
        Removes a tool from the registry. Returns True if removed, False if not found.
        """
        norm_name = name.strip().lower()
        with self._lock:
            if norm_name in self._tools:
                del self._tools[norm_name]
                return True
            return False

    def get(self, name: str) -> AgentTool:
        """
        Retrieves a registered tool by name. Raises ToolNotFoundError if missing.
        """
        norm_name = name.strip().lower()
        with self._lock:
            if norm_name not in self._tools:
                available = sorted(list(self._tools.keys()))
                raise ToolNotFoundError(
                    f"Tool '{norm_name}' is not registered. Available tools: {available}"
                )
            return self._tools[norm_name]

    def has(self, name: str) -> bool:
        """Checks if a tool name is currently registered."""
        norm_name = name.strip().lower()
        with self._lock:
            return norm_name in self._tools

    def has_tool(self, name: str) -> bool:
        """Alias for has(name)."""
        return self.has(name)

    def __contains__(self, name: str) -> bool:
        """Allows 'name in registry' syntax."""
        return self.has(name)

    def list_tools(self) -> List[str]:
        """Returns sorted list of registered tool names."""
        with self._lock:
            return sorted(list(self._tools.keys()))

    def get_all_tools(self) -> Dict[str, AgentTool]:
        """Returns a copy of all registered tool definitions."""
        with self._lock:
            return self._tools.copy()

    def get_tools_by_category(self, category: str) -> List[AgentTool]:
        """Returns list of tools matching a specific category."""
        norm_cat = category.strip().lower()
        with self._lock:
            return [t for t in self._tools.values() if t.category.lower() == norm_cat]

    def to_function_declarations(self) -> List[Dict[str, Any]]:
        """
        Converts all registered tools into a list of FunctionDeclaration schemas
        ready for binding with LLM providers (e.g. Gemini).
        """
        with self._lock:
            return [tool.to_function_declaration() for tool in self._tools.values()]

    def validate_tool_call(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validates arguments against the specified registered tool schema.
        """
        tool = self.get(tool_name)
        return tool.validate_arguments(arguments)

    def __len__(self) -> int:
        with self._lock:
            return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return self.has(name)
