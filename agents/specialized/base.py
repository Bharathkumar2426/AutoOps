"""base.py - Base Class for Specialized Engineering Agents.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.3)

Provides:
- SpecializedAgent: Base class for domain-focused engineering agents
  (Testing, Log Analysis, Code Analysis, Debugging, Coordinator).
- Encapsulates scoped subtask execution, structured LLM reasoning,
  inter-agent communication via MessageBus, and tool access.
"""

from typing import Optional, Dict, Any, List
import time
import json
import logging
import uuid

from llm.providers.base import LLMRequest, LLMResponse, ChatMessage
from llm.providers.manager import ProviderManager, create_default_provider_manager
from llm.structured.validators import parse_json_markdown, JSONParseError
from ..core.identity import AgentIdentity, AgentConfig, AgentRole
from ..core.lifecycle import AgentState
from ..core.task import AgentTask, AgentResponse, AgentExecutionRecord
from ..core.base import BaseAgent
from ..collaboration.messages import MessageBus, AgentMessage, MessageType
from ..collaboration.context import SubTask, SubTaskStatus
from ..tools.registry import AgentToolRegistry

logger = logging.getLogger(__name__)


class SpecializedAgent(BaseAgent):
    """
    Abstract base class for specialized engineering agents collaborating within a team.
    
    Subclasses implement `_process_subtask` to perform role-specific analysis
    and return structured findings dictionaries.
    """

    def __init__(
        self,
        identity: AgentIdentity,
        config: Optional[AgentConfig] = None,
        provider_manager: Optional[ProviderManager] = None,
        tool_registry: Optional[AgentToolRegistry] = None,
    ) -> None:
        super().__init__(
            identity=identity,
            config=config,
            provider_manager=provider_manager,
        )
        self.tool_registry = tool_registry
        self.last_telemetry: Dict[str, Any] = {}

    @property
    def role(self) -> AgentRole:
        """Returns the specialized agent's role."""
        return self.identity.role

    def execute_subtask(
        self,
        subtask: SubTask,
        scoped_context: Dict[str, Any],
        message_bus: Optional[MessageBus] = None,
        coordinator_id: str = "coordinator",
    ) -> Dict[str, Any]:
        """
        Executes a discrete decomposed subtask within the multi-agent collaboration framework.
        
        Lifecycle:
        1. Emits PROGRESS_UPDATE on message bus.
        2. Executes domain reasoning / tool execution via `_process_subtask`.
        3. Emits FINDINGS on message bus.
        4. Returns structured findings dictionary.
        """
        start_time = time.time()
        task_id = scoped_context.get("task_id", subtask.subtask_id)

        # 1. Send progress update
        if message_bus:
            message_bus.send(
                AgentMessage(
                    task_id=task_id,
                    subtask_id=subtask.subtask_id,
                    sender_id=self.agent_id,
                    sender_role=self.role,
                    receiver_id=coordinator_id,
                    receiver_role=AgentRole.COORDINATOR,
                    message_type=MessageType.PROGRESS_UPDATE,
                    content={
                        "status": "started",
                        "subtask_id": subtask.subtask_id,
                        "title": subtask.title,
                        "message": f"Specialized agent '{self.identity.name}' started subtask.",
                    },
                )
            )

        # 2. Process subtask
        try:
            findings = self._process_subtask(subtask, scoped_context)
            duration = time.time() - start_time
            self.last_telemetry = {
                "agent_id": self.agent_id,
                "role": self.role.value,
                "subtask_id": subtask.subtask_id,
                "duration_seconds": round(duration, 4),
                "status": "success",
            }

            # 3. Send findings on message bus
            if message_bus:
                message_bus.send(
                    AgentMessage(
                        task_id=task_id,
                        subtask_id=subtask.subtask_id,
                        sender_id=self.agent_id,
                        sender_role=self.role,
                        receiver_id=coordinator_id,
                        receiver_role=AgentRole.COORDINATOR,
                        message_type=MessageType.FINDINGS,
                        content={
                            "subtask_id": subtask.subtask_id,
                            "findings": findings,
                            "duration_seconds": round(duration, 4),
                        },
                    )
                )

            return findings

        except Exception as exc:
            duration = time.time() - start_time
            self.last_telemetry = {
                "agent_id": self.agent_id,
                "role": self.role.value,
                "subtask_id": subtask.subtask_id,
                "duration_seconds": round(duration, 4),
                "status": "failed",
                "error": str(exc),
            }
            if message_bus:
                message_bus.send(
                    AgentMessage(
                        task_id=task_id,
                        subtask_id=subtask.subtask_id,
                        sender_id=self.agent_id,
                        sender_role=self.role,
                        receiver_id=coordinator_id,
                        receiver_role=AgentRole.COORDINATOR,
                        message_type=MessageType.FAILURE,
                        content={
                            "subtask_id": subtask.subtask_id,
                            "error": str(exc),
                            "duration_seconds": round(duration, 4),
                        },
                    )
                )
            raise

    def execute(self, task: AgentTask) -> AgentResponse:
        """
        Standalone execution adhering to BaseAgent interface.
        Wraps the task into a synthetic subtask and runs `execute_subtask`.
        """
        self.initialize(f"Standalone execution for task '{task.task_id}'")
        self.lifecycle.transition_to(AgentState.RUNNING, "Starting analysis")

        start_time = time.time()
        subtask = SubTask(
            subtask_id=f"subtask_{uuid.uuid4().hex[:6]}",
            title=task.description[:60],
            description=task.description,
            assigned_role=self.role,
        )
        scoped_context = {
            "task_id": task.task_id,
            "subtask_id": subtask.subtask_id,
            "title": subtask.title,
            "description": subtask.description,
            "role": self.role.value,
            "relevant_evidence": dict(getattr(task, "context_hints", {}) or getattr(task, "context_data", {})),
            "prerequisite_findings": {},
        }

        try:
            findings = self.execute_subtask(subtask, scoped_context)
            duration = time.time() - start_time
            self.lifecycle.transition_to(AgentState.COMPLETED, "Analysis completed successfully")

            return AgentResponse(
                task_id=task.task_id,
                agent_id=self.agent_id,
                state=self.state,
                summary=f"Specialized analysis completed by {self.identity.name}",
                plan=None,
                execution_record=AgentExecutionRecord(
                    duration_seconds=round(duration, 4),
                    tools_executed=[],
                    telemetry=self.last_telemetry,
                ),
                metadata={"findings": findings},
            )
        except Exception as exc:
            duration = time.time() - start_time
            self.lifecycle.transition_to(AgentState.FAILED, f"Execution failed: {exc}")
            return AgentResponse(
                task_id=task.task_id,
                agent_id=self.agent_id,
                state=self.state,
                summary=f"Specialized analysis failed in {self.identity.name}",
                plan=None,
                error=str(exc),
                execution_record=AgentExecutionRecord(
                    duration_seconds=round(duration, 4),
                    tools_executed=[],
                    telemetry=self.last_telemetry,
                ),
            )

    def _query_llm(
        self,
        prompt: str,
        system_instruction: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Dispatches prompt to active provider and parses JSON response.
        Returns parsed dict or None if provider is unavailable or fails parsing.
        """
        try:
            provider = self.provider_manager.get_active_provider()
            if not provider:
                provider = self.provider_manager.get_provider("mock")
            if not provider:
                return None

            request = LLMRequest(
                prompt=prompt,
                messages=[
                    ChatMessage(role="system", content=system_instruction),
                    ChatMessage(role="user", content=prompt),
                ],
                system_instruction=system_instruction,
                temperature=self.config.temperature,
                max_tokens=self.config.max_output_tokens,
            )
            response = provider.generate(request)
            if response and response.text:
                try:
                    return parse_json_markdown(response.text)
                except (JSONParseError, ValueError):
                    logger.debug("Failed to parse JSON from LLM response in %s", self.identity.name)
            return None
        except Exception as exc:
            logger.debug("LLM query failed in %s: %s", self.identity.name, exc)
            return None

    def _process_subtask(
        self,
        subtask: SubTask,
        scoped_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Role-specific analysis implementation. Must be implemented by specialized subclasses.
        """
        raise NotImplementedError("Subclasses must implement _process_subtask.")
