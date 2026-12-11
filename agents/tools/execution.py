"""execution.py - Controlled and Safe Tool Execution Engine for AutoOps Agents.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.2)

Provides:
- ToolExecutionStatus: Canonical execution outcome statuses.
- ToolExecutionResult: Detailed telemetry, output, and error payload from tool invocation.
- ControlledToolExecutor: Enforces execution bounds, argument schemas, safety checks, and loop prevention.
"""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import enum
import time
import uuid

from ..safety.redaction import redact_secrets
from .base import (
    AgentTool,
    ToolNotFoundError,
    ToolArgumentError,
    ToolExecutionError,
)
from .registry import AgentToolRegistry


class ToolExecutionStatus(str, enum.Enum):
    """Execution status of an individual tool invocation."""
    SUCCESS = "success"
    ERROR = "error"
    BLOCKED = "blocked"


@dataclass
class ToolExecutionResult:
    """
    Structured outcome and operational telemetry for a tool execution.
    """
    tool_name: str
    call_id: str
    status: ToolExecutionStatus
    arguments: Dict[str, Any] = field(default_factory=dict)
    result: Optional[Any] = None
    error: Optional[str] = None
    duration_seconds: float = 0.0
    timestamp: float = field(default_factory=time.time)

    @property
    def is_success(self) -> bool:
        return self.status == ToolExecutionStatus.SUCCESS

    def to_dict(self) -> Dict[str, Any]:
        """Serializes result to dictionary."""
        return {
            "tool_name": self.tool_name,
            "call_id": self.call_id,
            "status": self.status.value,
            "arguments": dict(self.arguments),
            "result": self.result,
            "error": self.error,
            "duration_seconds": round(self.duration_seconds, 4),
            "timestamp": self.timestamp,
        }


class ControlledToolExecutor:
    """
    Controlled tool execution engine enforcing AutoOps Phase 8 safety boundaries.
    
    Safety Invariants:
    1. Executes only tools explicitly registered in the provided AgentToolRegistry.
    2. Validates all tool arguments against the tool's schema before execution.
    3. Rejects dangerous strings, shell injection attempts, and arbitrary code patterns.
    4. Catches tool exceptions without crashing the agent.
    5. Bounded execution: enforces configurable maximum tool executions per run.
    """

    # Forbidden security patterns to prevent prompt injection / malicious execution
    FORBIDDEN_PATTERNS = [
        "rm -rf",
        "format c:",
        "__import__",
        "eval(",
        "exec(",
        "subprocess.",
        "os.system",
        "shutil.rmtree",
        "powershell -c",
        "cmd.exe /c",
    ]

    def __init__(
        self,
        registry: AgentToolRegistry,
        max_executions_per_run: int = 10,
        default_timeout_seconds: Optional[float] = 30.0,
        max_retries: int = 0,
        backoff_base_seconds: float = 0.05,
    ) -> None:
        self.registry = registry
        self.max_executions_per_run = max_executions_per_run
        self.default_timeout_seconds = default_timeout_seconds
        self.max_retries = max(0, max_retries)
        self.backoff_base_seconds = max(0.0, backoff_base_seconds)
        self.history: List[ToolExecutionResult] = []

    @staticmethod
    def is_transient_error(exc: Exception) -> bool:
        """Classifies transient I/O/timeout errors vs. permanent validation/logic errors."""
        return isinstance(exc, (TimeoutError, FuturesTimeoutError, ConnectionError, OSError))

    def reset(self) -> None:
        """Clears execution history for a new run."""
        self.history.clear()

    def check_safety_guards(self, tool_name: str, arguments: Dict[str, Any]) -> Optional[str]:
        """
        Scans arguments for unsafe code injection or system command patterns.
        Returns error string if a violation is detected, None otherwise.
        """
        def _scan_val(val: Any) -> Optional[str]:
            if isinstance(val, str):
                val_lower = val.lower()
                for pattern in self.FORBIDDEN_PATTERNS:
                    if pattern in val_lower:
                        return f"Argument violates safety boundaries: contains forbidden pattern '{pattern}'"
            elif isinstance(val, dict):
                for k, v in val.items():
                    res = _scan_val(k) or _scan_val(v)
                    if res:
                        return res
            elif isinstance(val, list):
                for item in val:
                    res = _scan_val(item)
                    if res:
                        return res
            return None

        return _scan_val(arguments)

    def execute(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        call_id: Optional[str] = None,
    ) -> ToolExecutionResult:
        """
        Executes a single tool call within controlled boundaries.
        """
        start_time = time.perf_counter()
        effective_call_id = call_id or f"call_{uuid.uuid4().hex[:8]}"
        raw_args = arguments or {}

        # 1. Enforce execution quota
        if len(self.history) >= self.max_executions_per_run:
            duration = time.perf_counter() - start_time
            result = ToolExecutionResult(
                tool_name=tool_name,
                call_id=effective_call_id,
                status=ToolExecutionStatus.BLOCKED,
                arguments=raw_args,
                error=f"Execution limit exceeded: max {self.max_executions_per_run} tool calls reached.",
                duration_seconds=duration,
            )
            self.history.append(result)
            return result

        # 2. Check safety boundaries on arguments
        safety_violation = self.check_safety_guards(tool_name, raw_args)
        if safety_violation:
            duration = time.perf_counter() - start_time
            result = ToolExecutionResult(
                tool_name=tool_name,
                call_id=effective_call_id,
                status=ToolExecutionStatus.BLOCKED,
                arguments=raw_args,
                error=safety_violation,
                duration_seconds=duration,
            )
            self.history.append(result)
            return result

        # 3. Lookup tool in registry
        try:
            tool = self.registry.get(tool_name)
        except ToolNotFoundError as exc:
            duration = time.perf_counter() - start_time
            result = ToolExecutionResult(
                tool_name=tool_name,
                call_id=effective_call_id,
                status=ToolExecutionStatus.ERROR,
                arguments=raw_args,
                error=str(exc),
                duration_seconds=duration,
            )
            self.history.append(result)
            return result

        # 4. Validate arguments against schema
        try:
            validated_args = tool.validate_arguments(raw_args)
        except ToolArgumentError as exc:
            duration = time.perf_counter() - start_time
            result = ToolExecutionResult(
                tool_name=tool_name,
                call_id=effective_call_id,
                status=ToolExecutionStatus.ERROR,
                arguments=raw_args,
                error=str(exc),
                duration_seconds=duration,
            )
            self.history.append(result)
            return result

        # 5. Execute tool callable with bounded timeout and transient-only retry
        timeout_sec = self.default_timeout_seconds
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                if timeout_sec is not None and timeout_sec > 0:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        fut = pool.submit(tool.func, **validated_args)
                        output = fut.result(timeout=timeout_sec)
                else:
                    output = tool.func(**validated_args)
                duration = time.perf_counter() - start_time
                result = ToolExecutionResult(
                    tool_name=tool_name,
                    call_id=effective_call_id,
                    status=ToolExecutionStatus.SUCCESS,
                    arguments=validated_args,
                    result=output,
                    duration_seconds=duration,
                )
                self.history.append(result)
                return result
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries and self.is_transient_error(exc):
                    time.sleep(self.backoff_base_seconds * (2 ** attempt))
                    continue
                break

        duration = time.perf_counter() - start_time
        err_msg = (
            f"Tool execution timed out after {timeout_sec}s"
            if isinstance(last_exc, (TimeoutError, FuturesTimeoutError))
            else f"Tool execution failed: {type(last_exc).__name__}: {redact_secrets(str(last_exc))}"
        )
        result = ToolExecutionResult(
            tool_name=tool_name,
            call_id=effective_call_id,
            status=ToolExecutionStatus.ERROR,
            arguments=validated_args,
            error=err_msg,
            duration_seconds=duration,
        )
        self.history.append(result)
        return result
