"""planner.py - Autonomous Engineering Planning Agent.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Provides:
- EngineeringPlanningAgent: Concrete agent implementing structured engineering task planning.
- Integrates with ProviderManager, StructuredOutputParser, and AgentLifecycleManager.
- Truthfully reports provider telemetry and simulation flags.
"""

from typing import Optional, Dict, Any, List
import time
import os
import logging

from llm.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
    ChatMessage,
)
from llm.fundamentals.generation_config import GenerationConfig
from llm.providers.manager import ProviderManager, create_default_provider_manager
from llm.structured.output_parser import StructuredOutputParser
from llm.structured.validators import JSONParseError, SchemaValidationError

from ..core.identity import AgentIdentity, AgentConfig, AgentRole
from ..core.lifecycle import AgentState, InvalidStateTransitionError
from ..core.task import AgentTask, AgentResponse, AgentExecutionRecord
from ..core.base import BaseAgent, AgentSafetyError
from .models import EngineeringPlan
from .prompts import AgentPlanningPromptBuilder
from ..mock_provider import DeterministicAgentMockProvider

logger = logging.getLogger(__name__)


class EngineeringPlanningAgent(BaseAgent):
    """
    Autonomous engineering planning agent for AutoOps.
    
    Transforms natural language engineering tasks and workspace evidence into
    rigorous, phased, dependency-aware EngineeringPlan objects.
    """

    def __init__(
        self,
        identity: Optional[AgentIdentity] = None,
        config: Optional[AgentConfig] = None,
        provider_manager: Optional[ProviderManager] = None,
        prompt_builder: Optional[AgentPlanningPromptBuilder] = None,
    ) -> None:
        agent_identity = identity or AgentIdentity(
            name="EngineeringPlanner",
            role=AgentRole.PLANNER,
            description="Autonomous agent specializing in task decomposition, evidence analysis, and structured engineering planning.",
            capabilities=["task_understanding", "dependency_mapping", "fact_assumption_separation", "verification_planning"],
        )

        super().__init__(
            identity=agent_identity,
            config=config or AgentConfig(),
            provider_manager=provider_manager or create_default_provider_manager(),
        )

        # Ensure mock provider is available in provider manager for safe offline execution
        if "mock" not in self.provider_manager.list_providers():
            self.provider_manager.register_provider("mock", DeterministicAgentMockProvider(), is_default=False)

        self.prompt_builder = prompt_builder or AgentPlanningPromptBuilder(
            system_prompt=self.config.system_prompt_override,
        )
        self.output_parser = StructuredOutputParser(EngineeringPlan)

    def execute(self, task: AgentTask) -> AgentResponse:
        """
        Executes engineering planning on the provided task.
        
        Lifecycle:
        - Must be in INITIALIZED state (or auto-initializes if CREATED).
        - Transitions to RUNNING during execution.
        - Transitions to COMPLETED on success, or FAILED on error.
        """
        self.verify_safety_boundaries()

        start_time = time.time()
        initial_state = self.lifecycle.state

        # Auto-initialize if currently in CREATED state
        if initial_state == AgentState.CREATED:
            self.initialize("Auto-initialized prior to task execution")
            initial_state = AgentState.INITIALIZED

        # Transition to RUNNING
        self.lifecycle.transition_to(
            AgentState.RUNNING,
            reason=f"Beginning planning execution for task '{task.task_id}'",
            metadata={"task_id": task.task_id, "priority": task.priority.value},
        )

        # Populate agent context
        self.context.set_task(task)

        # Determine target provider
        target_provider = (
            self.config.provider_name
            or os.environ.get("AUTOOPS_LLM_PROVIDER")
            or "mock"
        ).strip().lower()

        # Build prompt payload
        system_instruction = self.prompt_builder.build_system_message()
        user_prompt = self.prompt_builder.build_user_prompt(
            task=task,
            evidence_blocks=self.context.get_evidence_blocks(),
        )

        messages = [
            ChatMessage(role="system", content=system_instruction),
            ChatMessage(role="user", content=user_prompt),
        ]

        llm_request = LLMRequest(
            prompt=f"{system_instruction}\n\n{user_prompt}",
            messages=messages,
            model=self.config.model_name,
            config=GenerationConfig(
                temperature=self.config.temperature,
                max_output_tokens=4096,
                response_mime_type="application/json",
                response_schema=EngineeringPlan,
            ),
            timeout=self.config.timeout_seconds,
            metadata={
                "task_id": task.task_id,
                "agent_id": self.agent_id,
                "system_instruction": system_instruction,
                "response_mime_type": "application/json",
                "response_schema": EngineeringPlan,
            },
        )

        plan: Optional[EngineeringPlan] = None
        error_message: Optional[str] = None
        provider_used = target_provider
        model_used = self.config.model_name or "unknown"
        is_simulated = False
        token_usage_dict: Optional[Dict[str, int]] = None

        try:
            # Generate response via ProviderManager
            response: LLMResponse = self.provider_manager.generate(
                llm_request,
                provider_name=target_provider,
            )

            provider_used = response.provider or target_provider
            model_used = response.model or model_used
            is_simulated = bool(
                response.metadata.get("is_simulated", False)
                or target_provider in {"mock", "mock-agent", "mock-offline"}
            )

            if response.usage:
                token_usage_dict = {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

            # Parse and validate structured EngineeringPlan output
            plan = self.output_parser.parse(response.text)

            # Record assistant turn in context
            self.context.add_assistant_turn(response.text)

            # Transition to COMPLETED
            self.lifecycle.transition_to(
                AgentState.COMPLETED,
                reason="Engineering plan successfully generated and validated against schema.",
                metadata={"steps_count": len(plan.steps)},
            )

        except (ProviderError, JSONParseError, SchemaValidationError, Exception) as exc:
            error_message = f"{type(exc).__name__}: {str(exc)}"
            logger.error("Agent planning failed for task '%s': %s", task.task_id, error_message)

            # Transition to FAILED
            if self.lifecycle.state == AgentState.RUNNING:
                self.lifecycle.transition_to(
                    AgentState.FAILED,
                    reason=f"Planning failed: {error_message}",
                )

        end_time = time.time()
        duration = end_time - start_time

        # Construct execution audit record
        execution_record = AgentExecutionRecord(
            task_id=task.task_id,
            agent_id=self.agent_id,
            start_time=start_time,
            end_time=end_time,
            duration_seconds=duration,
            initial_state=initial_state,
            final_state=self.lifecycle.state,
            transitions=self.lifecycle.history,
            provider_used=provider_used,
            model_used=model_used,
            is_simulated=is_simulated,
            token_usage=token_usage_dict,
        )

        # Assemble summary and response
        summary_text = (
            plan.summary() if plan else f"Planning execution failed: {error_message}"
        )

        return AgentResponse(
            task_id=task.task_id,
            agent_id=self.agent_id,
            state=self.lifecycle.state,
            plan=plan,
            summary=summary_text,
            known_facts=plan.known_facts if plan else [],
            working_assumptions=plan.working_assumptions if plan else [],
            execution_record=execution_record,
            error=error_message,
        )
