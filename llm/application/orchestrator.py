"""orchestrator.py - Lightweight LLM Application Orchestrator.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- LLMApplicationOrchestrator: Coordinates prompt construction, model selection, provider routing,
  structured output validation, and safe tool execution.
- OrchestrationResult: Unified container with generated text, validated schemas, and tool outcomes.

Execution Workflow:
1. Construct prompt using Phase 6.1 templates or raw user instruction.
2. Inject schema constraints if a structured output is requested.
3. Route through Phase 6.2 ProviderManager.
4. Parse and validate output using StructuredOutputParser.
5. Identify and execute approved tools via ToolExecutor.
6. Enforce human approval for sensitive actions.
7. Record messages in ConversationManager.
"""

import time
import json
from typing import Optional, Dict, Any, List, Type, TypeVar
from dataclasses import dataclass, field
from pydantic import BaseModel

from ..providers.base import LLMRequest, LLMResponse, BaseLLMProvider
from ..providers.manager import ProviderManager, create_default_provider_manager
from ..fundamentals.generation_config import GenerationConfig
from ..prompting.templates import PromptTemplate
from ..structured.output_parser import StructuredOutputParser
from ..structured.validators import JSONParseError, SchemaValidationError
from ..tools.tool_registry import ToolRegistry
from ..tools.approval import ApprovalManager, ApprovalStatus
from ..tools.tool_executor import ToolExecutor
from ..tools.tool_schemas import ToolCallRequest, ToolCallResult, ToolExecutionStatus
from ..conversation.manager import ConversationManager

T = TypeVar("T", bound=BaseModel)


@dataclass
class OrchestrationResult:
    """Normalized output from an orchestrated LLM application task."""
    text: str
    structured_data: Optional[Any] = None
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    tool_results: List[ToolCallResult] = field(default_factory=list)
    provider_used: str = ""
    model_used: str = ""
    latency_seconds: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "structured_data": self.structured_data.model_dump() if hasattr(self.structured_data, "model_dump") else self.structured_data,
            "tool_calls": [{"id": c.call_id, "name": c.tool_name, "args": c.arguments} for c in self.tool_calls],
            "tool_results": [r.to_dict() for r in self.tool_results],
            "provider_used": self.provider_used,
            "model_used": self.model_used,
            "latency_seconds": self.latency_seconds,
            "metadata": self.metadata
        }


class LLMApplicationOrchestrator:
    """
    Lightweight orchestration engine integrating prompts, providers, schemas, tools, and conversations.
    """

    def __init__(
        self,
        provider_manager: Optional[ProviderManager] = None,
        tool_registry: Optional[ToolRegistry] = None,
        approval_manager: Optional[ApprovalManager] = None,
        conversation_manager: Optional[ConversationManager] = None
    ):
        self.provider_manager = provider_manager or create_default_provider_manager()
        self.tool_registry = tool_registry or ToolRegistry()
        self.approval_manager = approval_manager or ApprovalManager()
        self.tool_executor = ToolExecutor(
            registry=self.tool_registry,
            approval_manager=self.approval_manager
        )
        self.conversation_manager = conversation_manager or ConversationManager()

    def run_task(
        self,
        user_input: str,
        template: Optional[PromptTemplate] = None,
        template_vars: Optional[Dict[str, Any]] = None,
        schema: Optional[Type[T]] = None,
        provider_name: Optional[str] = None,
        fallback_providers: Optional[List[str]] = None,
        generation_config: Optional[GenerationConfig] = None,
        execute_tool_calls: bool = True,
        approval_id: Optional[str] = None
    ) -> OrchestrationResult:
        """
        Executes an end-to-end orchestrated task.
        """
        start_time = time.perf_counter()

        # 1. Prompt Construction
        if template:
            prompt_content = template.render(**(template_vars or {}))
        else:
            prompt_content = user_input

        # 2. Inject schema format instructions if structured output requested
        parser: Optional[StructuredOutputParser] = None
        if schema:
            parser = StructuredOutputParser(schema)
            prompt_content = f"{prompt_content.strip()}\n\n{parser.get_format_instructions()}"

        # 3. Update Conversation History
        self.conversation_manager.add_user_message(prompt_content)
        context_messages = self.conversation_manager.get_context_messages()

        # 4. Configure Request & Route via ProviderManager
        gen_cfg = generation_config or GenerationConfig.deterministic(max_output_tokens=1024)
        request = LLMRequest(
            messages=context_messages,
            config=gen_cfg,
            metadata={"orchestrated": True}
        )

        response = self.provider_manager.generate(
            request=request,
            provider_name=provider_name,
            fallback_providers=fallback_providers
        )

        # 5. Process Output & Structured Parsing
        parsed_data = None
        if parser:
            parsed_data = parser.parse(response.text)

        # 6. Check for Tool Call Invocations (from response metadata or JSON tool_call field)
        tool_calls: List[ToolCallRequest] = []
        tool_results: List[ToolCallResult] = []

        # Check if the response contains an explicit tool invocation request
        # Can be signaled via raw JSON with a "tool_call" key or metadata
        if "tool_call" in response.metadata:
            tc_dict = response.metadata["tool_call"]
            tool_calls.append(ToolCallRequest(
                call_id=tc_dict.get("id", "call_1"),
                tool_name=tc_dict.get("name", ""),
                arguments=tc_dict.get("arguments", {})
            ))
        elif response.text.strip().startswith("{") and '"tool_call"' in response.text:
            try:
                parsed_json = json.loads(response.text)
                if "tool_call" in parsed_json:
                    tc = parsed_json["tool_call"]
                    tool_calls.append(ToolCallRequest(
                        call_id=tc.get("id", "call_1"),
                        tool_name=tc.get("name", ""),
                        arguments=tc.get("arguments", {})
                    ))
            except Exception:
                pass

        # 7. Execute Tools if requested and approved
        if execute_tool_calls and tool_calls:
            for tc in tool_calls:
                res = self.tool_executor.execute(tc, approval_id=approval_id)
                tool_results.append(res)
                # Add tool result to conversation history
                self.conversation_manager.add_tool_result(
                    tool_call_id=tc.call_id,
                    tool_name=tc.tool_name,
                    content=str(res.result) if res.result is not None else str(res.error)
                )

        # Record assistant reply in conversation manager
        self.conversation_manager.add_assistant_message(
            content=response.text,
            tool_calls=[{"id": c.call_id, "name": c.tool_name, "args": c.arguments} for c in tool_calls] if tool_calls else None
        )

        total_latency = time.perf_counter() - start_time

        return OrchestrationResult(
            text=response.text,
            structured_data=parsed_data,
            tool_calls=tool_calls,
            tool_results=tool_results,
            provider_used=response.provider,
            model_used=response.model,
            latency_seconds=total_latency,
            metadata=response.metadata
        )
