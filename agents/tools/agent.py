"""agent.py - Intelligent Engineering Agent with Function Calling and Tool Execution.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.2)

Provides:
- ToolAwarePlanningAgent: Agent that discovers registered engineering tools,
  interacts via LLM function calling, executes tools safely, and incorporates
  tool-derived facts into structured engineering plans and responses.
"""

from typing import Optional, Dict, Any, List
import time
import os
import json
import logging
import uuid

from llm.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
    ChatMessage,
    ToolCall,
)
from llm.fundamentals.generation_config import GenerationConfig
from llm.providers.manager import ProviderManager, create_default_provider_manager
from llm.structured.output_parser import StructuredOutputParser
from llm.structured.validators import JSONParseError, SchemaValidationError, parse_json_markdown

from ..core.identity import AgentIdentity, AgentConfig, AgentRole
from ..core.lifecycle import AgentState
from ..core.task import AgentTask, AgentResponse, AgentExecutionRecord
from ..core.base import BaseAgent, AgentSafetyError
from ..planning.models import EngineeringPlan, ExecutionStep
from ..planning.prompts import AgentPlanningPromptBuilder
from ..mock_provider import DeterministicAgentMockProvider

from .registry import AgentToolRegistry
from .execution import ControlledToolExecutor, ToolExecutionResult
from .builtin import create_default_engineering_tools

logger = logging.getLogger(__name__)


class ToolAwarePlanningAgent(BaseAgent):
    """
    Intelligent software engineering agent integrating LLM function calling and tool execution.
    
    Capabilities:
    1. Discovers registered engineering tools and binds them to LLM requests.
    2. Executes LLM-requested tools via ControlledToolExecutor.
    3. Handles multi-turn function calling with bounded iterations to prevent loops.
    4. Distinguishes tool-derived verified facts from hypotheses and working assumptions.
    5. Produces final structured engineering responses with plan, executed tools, and telemetry.
    """

    def __init__(
        self,
        identity: Optional[AgentIdentity] = None,
        config: Optional[AgentConfig] = None,
        provider_manager: Optional[ProviderManager] = None,
        tool_registry: Optional[AgentToolRegistry] = None,
        prompt_builder: Optional[AgentPlanningPromptBuilder] = None,
        max_tool_iterations: int = 5,
    ) -> None:
        agent_identity = identity or AgentIdentity(
            name="ToolAwareEngineeringPlanner",
            role=AgentRole.PLANNER,
            description="Autonomous engineering agent capable of planning, function calling, and safe tool execution.",
            capabilities=[
                "task_decomposition",
                "function_calling",
                "controlled_tool_execution",
                "tool_evidence_incorporation",
                "fact_assumption_separation",
                "verification_strategy",
            ],
        )

        super().__init__(
            identity=agent_identity,
            config=config or AgentConfig(),
            provider_manager=provider_manager or create_default_provider_manager(),
        )

        # Register deterministic mock provider if missing
        if "mock" not in self.provider_manager.list_providers():
            self.provider_manager.register_provider("mock", DeterministicAgentMockProvider(), is_default=False)

        self.tool_registry = tool_registry if tool_registry is not None else create_default_engineering_tools()
        self.tool_executor = ControlledToolExecutor(
            registry=self.tool_registry,
            max_executions_per_run=getattr(self.config, "max_tool_calls_per_task", 10),
        )
        self.prompt_builder = prompt_builder or AgentPlanningPromptBuilder(
            system_prompt=self.config.system_prompt_override,
        )
        self.output_parser = StructuredOutputParser(EngineeringPlan)
        self.max_tool_iterations = max_tool_iterations

    def execute(self, task: AgentTask) -> AgentResponse:
        """
        Executes the agent on the given engineering task using multi-turn tool interaction.
        """
        self.verify_safety_boundaries()
        self.tool_executor.reset()

        start_time = time.time()
        initial_state = self.lifecycle.state

        if initial_state == AgentState.CREATED:
            self.initialize("Auto-initialized prior to tool-aware task execution")
            initial_state = AgentState.INITIALIZED

        self.lifecycle.transition_to(
            AgentState.RUNNING,
            reason=f"Beginning tool-aware execution for task '{task.task_id}'",
            metadata={"task_id": task.task_id, "priority": task.priority.value},
        )

        self.context.set_task(task)

        target_provider = (
            self.config.provider_name
            or os.environ.get("AUTOOPS_LLM_PROVIDER")
            or "mock"
        ).strip().lower()

        # Build initial prompt
        system_instruction = self.prompt_builder.build_system_message()
        tool_descriptions = [
            f"- `{t.name}`: {t.description}"
            for t in self.tool_registry.get_all_tools().values()
        ]
        if tool_descriptions:
            system_instruction += (
                "\n\nAVAILABLE ENGINEERING TOOLS:\n"
                + "\n".join(tool_descriptions)
                + "\nYou may request tool execution when direct evidence or diagnosis is required."
            )

        user_prompt = self.prompt_builder.build_user_prompt(
            task=task,
            evidence_blocks=self.context.get_evidence_blocks(),
        )

        dialogue_messages: List[ChatMessage] = [
            ChatMessage(role="system", content=system_instruction),
            ChatMessage(role="user", content=user_prompt),
        ]

        executed_tools: List[Dict[str, Any]] = []
        tool_derived_facts: List[str] = []
        unresolved_issues: List[str] = []

        total_input_tokens = 0
        total_output_tokens = 0
        actual_provider_used = target_provider
        actual_model_used = self.config.model_name or "default"
        is_simulated = (target_provider == "mock")

        iterations = 0
        terminal_response: Optional[LLMResponse] = None

        try:
            while iterations < self.max_tool_iterations:
                iterations += 1

                # Format available function declarations for LLM
                declarations = self.tool_registry.to_function_declarations()

                llm_request = LLMRequest(
                    prompt=f"{system_instruction}\n\n{dialogue_messages[-1].content}",
                    messages=list(dialogue_messages),
                    model=self.config.model_name,
                    config=GenerationConfig(
                        temperature=self.config.temperature,
                        max_output_tokens=4096,
                    ),
                    tools=declarations if declarations else None,
                    timeout=self.config.timeout_seconds,
                    metadata={
                        "task_id": task.task_id,
                        "agent_id": self.agent_id,
                        "system_instruction": system_instruction,
                        "tools": declarations if declarations else None,
                    },
                )

                # Route to LLM
                llm_resp: LLMResponse = self.provider_manager.generate(
                    llm_request,
                    provider_name=target_provider,
                )

                actual_provider_used = llm_resp.provider
                actual_model_used = llm_resp.model
                if llm_resp.metadata.get("is_simulated"):
                    is_simulated = True

                if llm_resp.usage:
                    total_input_tokens += llm_resp.usage.input_tokens or 0
                    total_output_tokens += llm_resp.usage.output_tokens or 0

                # Check if the model issued tool calls
                if llm_resp.has_tool_calls and llm_resp.tool_calls:
                    # Model requested tool execution
                    dialogue_messages.append(
                        ChatMessage(
                            role="model",
                            content=llm_resp.text or "",
                            tool_calls=llm_resp.tool_calls,
                        )
                    )

                    for tool_call in llm_resp.tool_calls:
                        # Controlled execution
                        exec_res: ToolExecutionResult = self.tool_executor.execute(
                            tool_name=tool_call.name,
                            arguments=tool_call.arguments,
                            call_id=tool_call.call_id,
                        )
                        executed_tools.append(exec_res.to_dict())

                        # Record evidence & facts
                        if exec_res.is_success:
                            fact_str = f"[Tool Evidence: {tool_call.name}] Result: {json.dumps(exec_res.result)}"
                            tool_derived_facts.append(fact_str)
                            self.context.add_evidence(
                                key=f"tool_out_{tool_call.name}_{uuid.uuid4().hex[:4]}",
                                content=str(exec_res.result),
                                source=f"tool:{tool_call.name}",
                            )
                            tool_content = exec_res.result
                        else:
                            unresolved_issues.append(
                                f"Tool '{tool_call.name}' error: {exec_res.error}"
                            )
                            tool_content = {"error": exec_res.error}

                        # Feed result back to model in next message
                        dialogue_messages.append(
                            ChatMessage(
                                role="tool",
                                content=json.dumps(tool_content),
                                name=tool_call.name,
                                tool_call_id=tool_call.call_id,
                            )
                        )
                    # Continue multi-turn loop
                    continue
                else:
                    # Model produced a terminal textual response
                    terminal_response = llm_resp
                    break

            if iterations >= self.max_tool_iterations and terminal_response is None:
                unresolved_issues.append(
                    f"Reached maximum tool call iterations ({self.max_tool_iterations}) without final response."
                )

            # Process final response
            final_text = terminal_response.text if terminal_response else ""
            parsed_plan: Optional[EngineeringPlan] = None

            if final_text and ("{" in final_text and "}" in final_text):
                try:
                    plan_data = parse_json_markdown(final_text)
                    parsed_plan = EngineeringPlan.model_validate(plan_data)
                except Exception:
                    parsed_plan = None

            # If no structured plan was extracted, construct one from execution context
            if parsed_plan is None:
                parsed_plan = EngineeringPlan(
                    task_understanding=f"Executed task '{task.objective}' with {len(executed_tools)} tool call(s).",
                    main_objective=task.objective,
                    relevant_constraints=[c.description for c in task.constraints],
                    known_facts=tool_derived_facts or ["Task analyzed using available tools."],
                    working_assumptions=["Plan synthesized from tool investigation output."],
                    steps=[
                        ExecutionStep(
                            step_number=idx,
                            title=f"Execute {t.get('tool_name', 'tool')}",
                            description=f"Tool executed with status '{t.get('status')}'. Result: {str(t.get('result'))[:80]}",
                            expected_outcome="Telemetry and findings recorded.",
                            associated_tool=t.get("tool_name"),
                            tool_arguments=t.get("arguments"),
                        )
                        for idx, t in enumerate(executed_tools, start=1)
                    ] if executed_tools else [
                        ExecutionStep(
                            step_number=1,
                            title="Task Investigation",
                            description=final_text[:120] if final_text else "Investigation completed.",
                            expected_outcome="Task analysis complete.",
                        )
                    ],
                    potential_risks=["Residual issues identified during tool execution."] if unresolved_issues else [],
                    completion_criteria=["Tool execution verified and results incorporated."],
                    verification_strategy="Review executed tool outcomes and re-verify test suite.",
                )
            else:
                # Merge tool-derived facts into plan known_facts
                for fact in tool_derived_facts:
                    if fact not in parsed_plan.known_facts:
                        parsed_plan.known_facts.append(fact)

            duration = time.time() - start_time

            # Transition to COMPLETED
            self.lifecycle.transition_to(
                AgentState.COMPLETED,
                reason=f"Task completed successfully with {len(executed_tools)} tool execution(s).",
            )

            execution_record = AgentExecutionRecord(
                task_id=task.task_id,
                agent_id=self.agent_id,
                start_time=start_time,
                end_time=time.time(),
                duration_seconds=duration,
                initial_state=initial_state,
                final_state=self.lifecycle.state,
                transitions=self.lifecycle.history,
                provider_used=actual_provider_used,
                model_used=actual_model_used,
                is_simulated=is_simulated,
                token_usage={
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "total_tokens": total_input_tokens + total_output_tokens,
                } if total_input_tokens or total_output_tokens else None,
                metadata={
                    "tool_iterations": iterations,
                    "tools_executed_count": len(executed_tools),
                },
            )

            return AgentResponse(
                task_id=task.task_id,
                agent_id=self.agent_id,
                state=self.lifecycle.state,
                summary=f"Task completed with {len(executed_tools)} tool call(s) and {len(parsed_plan.known_facts)} verified fact(s).",
                plan=parsed_plan,
                known_facts=parsed_plan.known_facts,
                working_assumptions=parsed_plan.working_assumptions,
                executed_tools=executed_tools,
                unresolved_issues=unresolved_issues,
                execution_record=execution_record,
                metadata={
                    "tools_executed": [t.get("tool_name") for t in executed_tools],
                },
            )

        except Exception as exc:
            duration = time.time() - start_time
            err_msg = f"Tool-aware execution failed: {type(exc).__name__}: {str(exc)}"
            logger.error(err_msg, exc_info=True)

            try:
                self.lifecycle.transition_to(AgentState.FAILED, reason=err_msg)
            except Exception:
                pass

            execution_record = AgentExecutionRecord(
                task_id=task.task_id,
                agent_id=self.agent_id,
                start_time=start_time,
                end_time=time.time(),
                duration_seconds=duration,
                initial_state=initial_state,
                final_state=self.lifecycle.state,
                transitions=self.lifecycle.history,
                provider_used=actual_provider_used,
                model_used=actual_model_used,
                is_simulated=is_simulated,
            )

            return AgentResponse(
                task_id=task.task_id,
                agent_id=self.agent_id,
                state=self.lifecycle.state,
                summary=f"Execution failed: {err_msg}",
                executed_tools=executed_tools,
                unresolved_issues=unresolved_issues + [err_msg],
                execution_record=execution_record,
                error=err_msg,
            )
