"""tool_executor.py - Safe Execution Engine for Registered Application Tools.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- ToolExecutor: Orchestrates argument validation, security approval checks, and tool execution.
- Least-Privilege Controls: Prohibits arbitrary shell commands, code execution, or unapproved actions.
"""

import time
from typing import Optional, Dict, Any

from .tool_schemas import ToolCallRequest, ToolCallResult, ToolExecutionStatus
from .tool_registry import ToolRegistry, ToolNotFoundError, ToolArgumentError
from .approval import ApprovalManager, ApprovalStatus, ApprovalRequiredError, ApprovalDeniedError


class ToolExecutor:
    """
    Executes approved application tools while strictly enforcing argument schemas and approval policies.
    """

    def __init__(self, registry: ToolRegistry, approval_manager: Optional[ApprovalManager] = None):
        self.registry = registry
        self.approval_manager = approval_manager or ApprovalManager()

    def execute(
        self,
        request: ToolCallRequest,
        approval_id: Optional[str] = None
    ) -> ToolCallResult:
        """
        Executes a ToolCallRequest adhering to strict safety policies:
        1. Tool must be registered in ToolRegistry.
        2. Arguments must validate against parameter schemas.
        3. If tool requires approval, it cannot execute without an APPROVED request ID.
        4. Denied requests are permanently blocked.
        """
        start_time = time.perf_counter()

        # 1. Lookup Tool
        try:
            tool = self.registry.get_tool(request.tool_name)
        except ToolNotFoundError as exc:
            return ToolCallResult(
                call_id=request.call_id,
                tool_name=request.tool_name,
                status=ToolExecutionStatus.ERROR,
                error=str(exc),
                latency_seconds=time.perf_counter() - start_time
            )

        # 2. Validate Arguments
        try:
            validated_args = self.registry.validate_arguments(request.tool_name, request.arguments)
        except ToolArgumentError as exc:
            return ToolCallResult(
                call_id=request.call_id,
                tool_name=request.tool_name,
                status=ToolExecutionStatus.ERROR,
                error=str(exc),
                latency_seconds=time.perf_counter() - start_time
            )

        # 3. Check Approval Requirements
        if tool.requires_approval:
            if not approval_id:
                # Create a pending approval request
                record = self.approval_manager.create_request(
                    tool_name=request.tool_name,
                    arguments=validated_args
                )
                return ToolCallResult(
                    call_id=request.call_id,
                    tool_name=request.tool_name,
                    status=ToolExecutionStatus.APPROVAL_REQUIRED,
                    result={"approval_request_id": record.request_id},
                    error=f"Tool requires human approval. Approval request created with ID: '{record.request_id}'",
                    latency_seconds=time.perf_counter() - start_time
                )
            else:
                try:
                    record = self.approval_manager.get_record(approval_id)
                except KeyError:
                    return ToolCallResult(
                        call_id=request.call_id,
                        tool_name=request.tool_name,
                        status=ToolExecutionStatus.ERROR,
                        error=f"Invalid approval request ID: '{approval_id}'",
                        latency_seconds=time.perf_counter() - start_time
                    )

                if record.status == ApprovalStatus.DENIED:
                    return ToolCallResult(
                        call_id=request.call_id,
                        tool_name=request.tool_name,
                        status=ToolExecutionStatus.DENIED,
                        error=f"Execution DENIED by operator: {record.decision_reason or 'No reason provided'}",
                        latency_seconds=time.perf_counter() - start_time,
                        approval_recorded=True
                    )
                elif record.status == ApprovalStatus.PENDING:
                    return ToolCallResult(
                        call_id=request.call_id,
                        tool_name=request.tool_name,
                        status=ToolExecutionStatus.APPROVAL_REQUIRED,
                        result={"approval_request_id": record.request_id},
                        error=f"Approval request '{approval_id}' is still PENDING operator review.",
                        latency_seconds=time.perf_counter() - start_time
                    )
                elif record.status != ApprovalStatus.APPROVED:
                    return ToolCallResult(
                        call_id=request.call_id,
                        tool_name=request.tool_name,
                        status=ToolExecutionStatus.ERROR,
                        error=f"Unexpected approval status '{record.status.value}' for request '{approval_id}'.",
                        latency_seconds=time.perf_counter() - start_time
                    )

        # 4. Invoke the Function
        try:
            output = tool.func(**validated_args)
            return ToolCallResult(
                call_id=request.call_id,
                tool_name=request.tool_name,
                status=ToolExecutionStatus.SUCCESS,
                result=output,
                latency_seconds=time.perf_counter() - start_time,
                approval_recorded=tool.requires_approval
            )
        except Exception as exc:
            return ToolCallResult(
                call_id=request.call_id,
                tool_name=request.tool_name,
                status=ToolExecutionStatus.ERROR,
                error=f"Tool execution failed: {type(exc).__name__}: {str(exc)}",
                latency_seconds=time.perf_counter() - start_time,
                approval_recorded=tool.requires_approval
            )
