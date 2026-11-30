"""orchestrator.py - Multi-Agent Collaboration and Orchestration Engine.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.3)

Provides:
- MultiAgentOrchestrator: Manages team of specialized engineering agents, executes
  dependency-aware subtasks topologically, handles failures gracefully, prevents
  context contamination via scoped views, and coordinates result aggregation.
"""

from typing import Dict, Any, List, Optional, Set
import time
import logging

from ..core.identity import AgentRole
from ..core.task import AgentTask
from .messages import MessageBus, AgentMessage, MessageType
from .context import SubTask, SubTaskStatus, SharedCollaborationContext
from .report import EngineeringInvestigationReport, CollaborationResult
from ..specialized.base import SpecializedAgent
from ..specialized.coordinator import CoordinatorAgent

logger = logging.getLogger(__name__)


class MultiAgentOrchestrationError(RuntimeError):
    """Raised when orchestrator encounters an unrecoverable workflow error."""
    pass


class MultiAgentOrchestrator:
    """
    Dependency-aware orchestrator managing multi-agent collaboration workflows.
    
    Guarantees:
    - Topological subtask execution respecting prerequisite dependencies.
    - Graceful failure isolation: dependency failures block downstream tasks without crashing.
    - Role-based scoped context isolation preventing accidental context pollution.
    - Full message audit trail via MessageBus.
    - Final result synthesis into an EngineeringInvestigationReport.
    """

    def __init__(
        self,
        coordinator: Optional[CoordinatorAgent] = None,
        message_bus: Optional[MessageBus] = None,
    ) -> None:
        self.coordinator = coordinator or CoordinatorAgent()
        self.message_bus = message_bus or MessageBus()
        self._agents_by_role: Dict[AgentRole, SpecializedAgent] = {}
        self._agents_by_id: Dict[str, SpecializedAgent] = {}

        # Register coordinator
        self.register_agent(self.coordinator)

    def register_agent(self, agent: SpecializedAgent) -> None:
        """Registers a specialized engineering agent with the orchestrator."""
        self._agents_by_role[agent.role] = agent
        self._agents_by_id[agent.agent_id] = agent
        logger.debug("Registered agent '%s' (%s) [%s]", agent.identity.name, agent.agent_id, agent.role.value)

    def get_agent(self, role: AgentRole) -> Optional[SpecializedAgent]:
        """Retrieves a registered agent by role."""
        return self._agents_by_role.get(role)

    def list_registered_agents(self) -> List[Dict[str, Any]]:
        """Returns metadata for all registered agents."""
        return [
            {
                "agent_id": ag.agent_id,
                "name": ag.identity.name,
                "role": ag.role.value,
                "capabilities": list(ag.identity.capabilities),
            }
            for ag in self._agents_by_id.values()
        ]

    def orchestrate(
        self,
        task: AgentTask,
        context: Optional[SharedCollaborationContext] = None,
        subtasks: Optional[List[SubTask]] = None,
    ) -> CollaborationResult:
        """
        Executes a collaborative multi-agent engineering workflow.
        
        Execution steps:
        1. Initializes SharedCollaborationContext and ingests task context evidence.
        2. Decomposes task into subtasks (via coordinator or provided list).
        3. Emits initial task assignment messages on the message bus.
        4. Sequentially executes ready subtasks in dependency order.
        5. Handles subtask failures and marks downstream dependent tasks as BLOCKED.
        6. Aggregates findings and generates final EngineeringInvestigationReport.
        """
        start_time = time.time()
        collab_context = context or SharedCollaborationContext(overall_task=task)

        # Ingest task context hints / evidence
        evidence_dict = getattr(task, "context_hints", {}) or getattr(task, "context_data", {})
        if evidence_dict:
            for k, v in evidence_dict.items():
                collab_context.add_evidence(key=k, data=v, source="task_input")

        # Decompose into subtasks if not explicitly provided
        task_subtasks = subtasks or self.coordinator.decompose_task(task)
        for st in task_subtasks:
            collab_context.add_subtask(st)

        # Send initial assignment messages
        for st in task_subtasks:
            assigned_agent = self.get_agent(st.assigned_role)
            receiver_id = assigned_agent.agent_id if assigned_agent else "unassigned"
            self.message_bus.send(
                AgentMessage(
                    task_id=task.task_id,
                    subtask_id=st.subtask_id,
                    sender_id=self.coordinator.agent_id,
                    sender_role=AgentRole.COORDINATOR,
                    receiver_id=receiver_id,
                    receiver_role=st.assigned_role,
                    message_type=MessageType.TASK_ASSIGNMENT,
                    content={
                        "subtask_id": st.subtask_id,
                        "title": st.title,
                        "description": st.description,
                        "dependencies": list(st.dependencies),
                        "evidence_keys": list(st.evidence_keys),
                    },
                )
            )

        # Execute subtasks topologically
        self._execute_topological_workflow(task=task, context=collab_context)

        total_duration = time.time() - start_time

        # Coordinator aggregates findings into final report
        participating = self.list_registered_agents()
        report = self.coordinator.aggregate_results(
            overall_task=task,
            context=collab_context,
            duration=total_duration,
            participating_agents=participating,
        )

        # Determine overall workflow status
        if collab_context.is_all_completed():
            workflow_status = "success"
        elif collab_context.has_failures():
            workflow_status = "partial_failure"
        else:
            workflow_status = "inconclusive"

        # Check simulation status from active provider
        is_simulated = True
        try:
            active_prov = self.coordinator.provider_manager.get_active_provider()
            if active_prov and getattr(active_prov, "config", None):
                is_simulated = (active_prov.config.provider == "mock")
        except Exception:
            pass

        audit_log = self.message_bus.get_audit_log(task_id=task.task_id)

        return CollaborationResult(
            task_id=task.task_id,
            status=workflow_status,
            report=report,
            context=collab_context.to_dict(),
            audit_log=audit_log,
            duration_seconds=round(total_duration, 4),
            total_messages=len(audit_log),
            is_simulated=is_simulated,
            metadata={
                "subtask_count": len(task_subtasks),
                "agent_count": len(self._agents_by_id),
            },
        )

    def _execute_topological_workflow(
        self,
        task: AgentTask,
        context: SharedCollaborationContext,
    ) -> None:
        """
        Executes subtasks respecting dependency graph until all are completed or blocked.
        """
        max_iterations = 50
        iterations = 0

        while iterations < max_iterations:
            iterations += 1
            all_subtasks = context.list_subtasks()

            # Check if all subtasks are in terminal state
            pending_subtasks = [
                st for st in all_subtasks
                if st.status in (SubTaskStatus.PENDING, SubTaskStatus.IN_PROGRESS)
            ]
            if not pending_subtasks:
                break

            # Find subtasks whose dependencies are completely satisfied
            ready_subtasks: List[SubTask] = []
            for st in pending_subtasks:
                if st.status != SubTaskStatus.PENDING:
                    continue

                deps = st.dependencies
                if not deps:
                    ready_subtasks.append(st)
                    continue

                # Check status of each dependency
                dep_subtasks = [context.get_subtask(d) for d in deps if d in context._subtasks]
                
                # If any dependency failed or blocked, this subtask is blocked
                dep_failed = any(d.status in (SubTaskStatus.FAILED, SubTaskStatus.BLOCKED) for d in dep_subtasks)
                if dep_failed:
                    context.mark_blocked(
                        st.subtask_id,
                        f"Blocked due to failure of prerequisite dependency: {[d.subtask_id for d in dep_subtasks if d.status in (SubTaskStatus.FAILED, SubTaskStatus.BLOCKED)]}"
                    )
                    continue

                # If all dependencies are completed, ready to execute
                if all(d.status == SubTaskStatus.COMPLETED for d in dep_subtasks):
                    ready_subtasks.append(st)

            if not ready_subtasks:
                # No subtasks could proceed, check for deadlocks / unsatisfied dependencies
                for st in pending_subtasks:
                    if st.status == SubTaskStatus.PENDING:
                        context.mark_blocked(st.subtask_id, "Unresolvable dependency or deadlock.")
                break

            # Execute the ready wave of subtasks
            for st in ready_subtasks:
                self._execute_single_subtask(task=task, subtask=st, context=context)

    def _execute_single_subtask(
        self,
        task: AgentTask,
        subtask: SubTask,
        context: SharedCollaborationContext,
    ) -> None:
        """Executes a single subtask with its assigned specialized agent."""
        agent = self.get_agent(subtask.assigned_role)
        if not agent:
            error_msg = f"No specialized agent registered for role '{subtask.assigned_role.value}'"
            context.record_failure(subtask.subtask_id, "none", error_msg)
            return

        subtask.status = SubTaskStatus.IN_PROGRESS
        subtask.assigned_agent_id = agent.agent_id
        start_t = time.time()

        # Build role-scoped context
        scoped_context = context.get_scoped_context(subtask.subtask_id, agent.role)

        try:
            findings = agent.execute_subtask(
                subtask=subtask,
                scoped_context=scoped_context,
                message_bus=self.message_bus,
                coordinator_id=self.coordinator.agent_id,
            )
            duration = time.time() - start_t
            context.record_findings(
                subtask_id=subtask.subtask_id,
                agent_id=agent.agent_id,
                findings=findings,
                duration=duration,
            )
        except Exception as exc:
            duration = time.time() - start_t
            context.record_failure(
                subtask_id=subtask.subtask_id,
                agent_id=agent.agent_id,
                error=str(exc),
                duration=duration,
            )
