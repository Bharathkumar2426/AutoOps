"""task.py - Agent Tasks, Requests, and Response Models.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Provides:
- TaskPriority: Operational urgency indicators.
- TaskConstraint: Explicit boundaries and requirements governing execution.
- AgentTask: Natural language engineering request with structured metadata.
- AgentExecutionRecord: Execution audit record (timings, states, LLM telemetry).
- AgentResponse: Complete result representation separating facts, assumptions, and plans.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import enum
import time
import uuid

from .lifecycle import AgentState, StateTransitionRecord


class TaskPriority(str, enum.Enum):
    """Priority levels for engineering tasks."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class TaskConstraint:
    """Operational constraint or rule governing agent execution."""
    name: str
    description: str
    is_hard: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Serializes constraint to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "is_hard": self.is_hard,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskConstraint":
        """Reconstructs constraint from dictionary."""
        return cls(
            name=data.get("name", "unnamed_constraint"),
            description=data.get("description", ""),
            is_hard=data.get("is_hard", True),
        )


@dataclass
class AgentTask:
    """
    Representation of an engineering task submitted to an AutoOps agent.
    """
    description: str
    task_id: str = field(default_factory=lambda: f"task_{uuid.uuid4().hex[:8]}")
    objective: str = ""
    constraints: List[TaskConstraint] = field(default_factory=list)
    priority: TaskPriority = TaskPriority.MEDIUM
    context_hints: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.description or not self.description.strip():
            raise ValueError("AgentTask description cannot be empty or whitespace.")
        if not self.objective:
            self.objective = self.description.strip()

    @classmethod
    def create(
        cls,
        description: str,
        objective: Optional[str] = None,
        constraints: Optional[List[str]] = None,
        priority: TaskPriority = TaskPriority.MEDIUM,
        context_hints: Optional[Dict[str, Any]] = None,
        **metadata: Any,
    ) -> "AgentTask":
        """Convenience factory creating a validated AgentTask."""
        constraint_objs = [
            TaskConstraint(name=f"constraint_{idx}", description=c, is_hard=True)
            for idx, c in enumerate(constraints or [], start=1)
        ]
        return cls(
            description=description.strip(),
            objective=objective.strip() if objective else description.strip(),
            constraints=constraint_objs,
            priority=priority,
            context_hints=context_hints or {},
            metadata=metadata,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serializes task to dictionary."""
        return {
            "task_id": self.task_id,
            "description": self.description,
            "objective": self.objective,
            "constraints": [c.to_dict() for c in self.constraints],
            "priority": self.priority.value if isinstance(self.priority, TaskPriority) else str(self.priority),
            "context_hints": dict(self.context_hints),
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class AgentExecutionRecord:
    """
    Detailed operational telemetry and audit trail for an agent execution run.
    """
    task_id: str
    agent_id: str
    start_time: float
    end_time: float
    duration_seconds: float
    initial_state: AgentState
    final_state: AgentState
    transitions: List[StateTransitionRecord]
    provider_used: str = ""
    model_used: str = ""
    is_simulated: bool = False
    token_usage: Optional[Dict[str, int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes record to dictionary."""
        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_seconds": self.duration_seconds,
            "initial_state": self.initial_state.value,
            "final_state": self.final_state.value,
            "transitions": [t.to_dict() for t in self.transitions],
            "provider_used": self.provider_used,
            "model_used": self.model_used,
            "is_simulated": self.is_simulated,
            "token_usage": self.token_usage,
            "metadata": dict(self.metadata),
        }


@dataclass
class AgentResponse:
    """
    Standardized result emitted by an AutoOps agent.
    """
    task_id: str
    agent_id: str
    state: AgentState
    summary: str
    plan: Optional[Any] = None  # EngineeringPlan instance
    known_facts: List[str] = field(default_factory=list)
    working_assumptions: List[str] = field(default_factory=list)
    executed_tools: List[Dict[str, Any]] = field(default_factory=list)
    unresolved_issues: List[str] = field(default_factory=list)
    execution_record: Optional[AgentExecutionRecord] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_success(self) -> bool:
        """Returns True if the agent reached COMPLETED state without errors."""
        return self.state == AgentState.COMPLETED and self.error is None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes response to dictionary."""
        plan_dict = None
        if self.plan is not None:
            if hasattr(self.plan, "model_dump"):
                plan_dict = self.plan.model_dump()
            elif hasattr(self.plan, "to_dict"):
                plan_dict = self.plan.to_dict()
            elif isinstance(self.plan, dict):
                plan_dict = self.plan

        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "state": self.state.value if isinstance(self.state, AgentState) else str(self.state),
            "is_success": self.is_success,
            "summary": self.summary,
            "known_facts": list(self.known_facts),
            "working_assumptions": list(self.working_assumptions),
            "executed_tools": list(self.executed_tools),
            "unresolved_issues": list(self.unresolved_issues),
            "plan": plan_dict,
            "execution_record": self.execution_record.to_dict() if self.execution_record else None,
            "error": self.error,
            "metadata": dict(self.metadata),
        }

    def to_markdown(self) -> str:
        """Formats the agent response into audit-ready Markdown."""
        lines = [
            f"# AutoOps Agent Response: {self.task_id}",
            f"**Agent**: `{self.agent_id}` | **Status**: `{self.state.value.upper()}` | **Success**: `{self.is_success}`",
            "",
            "## Summary",
            self.summary,
            "",
        ]

        if self.error:
            lines.extend([
                "## Error",
                f"> **Failure**: {self.error}",
                "",
            ])

        if self.known_facts:
            lines.extend([
                "## Known Facts (Direct Evidence)",
                *[f"- {fact}" for fact in self.known_facts],
                "",
            ])

        if self.working_assumptions:
            lines.extend([
                "## Working Assumptions (To Be Verified)",
                *[f"- [Assumption] {asm}" for asm in self.working_assumptions],
                "",
            ])

        if self.executed_tools:
            lines.extend([
                "## Executed Tools",
                *[f"- **{t.get('tool_name', 'tool')}**: status `{t.get('status', 'unknown')}` ({t.get('duration_seconds', 0.0):.2f}s)" for t in self.executed_tools],
                "",
            ])

        if self.unresolved_issues:
            lines.extend([
                "## Unresolved Issues",
                *[f"- {issue}" for issue in self.unresolved_issues],
                "",
            ])

        if self.plan is not None and hasattr(self.plan, "to_markdown"):
            lines.extend([
                "## Execution Plan",
                self.plan.to_markdown(),
                "",
            ])

        if self.execution_record:
            rec = self.execution_record
            sim_str = "Simulated / Mock" if rec.is_simulated else "Genuine LLM"
            lines.extend([
                "## Execution Telemetry",
                f"- **Duration**: {rec.duration_seconds:.2f}s",
                f"- **Provider**: `{rec.provider_used}` ({sim_str})",
                f"- **Model**: `{rec.model_used}`",
            ])
            if rec.token_usage:
                lines.append(f"- **Tokens**: {rec.token_usage}")
            lines.append("")

        return "\n".join(lines)
