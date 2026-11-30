"""context.py - Shared Collaboration Context and Scoped Subtask State Management.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.3)

Provides:
- SubTaskStatus: Lifecycle state of individual decomposed subtasks.
- SubTask: Dependency-tracked engineering subtask assigned to a specialized agent.
- SharedCollaborationContext: Thread-safe collaboration state manager providing
  role-based scoped context to prevent accidental context contamination.
"""

from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass, field
import enum
import time
import threading

from ..core.identity import AgentRole
from ..core.task import AgentTask


class SubTaskStatus(str, enum.Enum):
    """Lifecycle status of an individual decomposed subtask."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


@dataclass
class SubTask:
    """
    Discrete engineering subtask within a multi-agent collaboration workflow.
    """
    subtask_id: str
    title: str
    description: str
    assigned_role: AgentRole
    assigned_agent_id: Optional[str] = None
    dependencies: List[str] = field(default_factory=list)
    evidence_keys: List[str] = field(default_factory=list)
    status: SubTaskStatus = SubTaskStatus.PENDING
    findings: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    duration_seconds: float = 0.0
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes subtask to dictionary."""
        return {
            "subtask_id": self.subtask_id,
            "title": self.title,
            "description": self.description,
            "assigned_role": self.assigned_role.value if isinstance(self.assigned_role, AgentRole) else str(self.assigned_role),
            "assigned_agent_id": self.assigned_agent_id,
            "dependencies": list(self.dependencies),
            "evidence_keys": list(self.evidence_keys),
            "status": self.status.value if isinstance(self.status, SubTaskStatus) else str(self.status),
            "findings": self.findings,
            "error": self.error,
            "duration_seconds": round(self.duration_seconds, 4),
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


class SharedCollaborationContext:
    """
    Thread-safe shared task context and state repository for multi-agent workflows.
    
    Responsibilities:
    - Maintains overall engineering task and decomposing subtasks.
    - Stores repository evidence artifacts.
    - Captures agent-specific findings and errors.
    - Provides role-scoped context views to prevent accidental context pollution.
    """

    def __init__(self, overall_task: AgentTask) -> None:
        self.overall_task = overall_task
        self.task_id = overall_task.task_id
        self._subtasks: Dict[str, SubTask] = {}
        self._evidence_store: Dict[str, Dict[str, Any]] = {}
        self._findings_store: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()
        self.created_at = time.time()

    def add_subtask(self, subtask: SubTask) -> None:
        """Registers a subtask in the collaboration workflow."""
        with self._lock:
            self._subtasks[subtask.subtask_id] = subtask

    def get_subtask(self, subtask_id: str) -> SubTask:
        """Retrieves a subtask by ID."""
        with self._lock:
            if subtask_id not in self._subtasks:
                raise KeyError(f"Subtask '{subtask_id}' not found in collaboration context.")
            return self._subtasks[subtask_id]

    def list_subtasks(self) -> List[SubTask]:
        """Returns all subtasks in registration order."""
        with self._lock:
            return list(self._subtasks.values())

    def add_evidence(self, key: str, data: Any, source: str = "shared") -> None:
        """Attaches an evidence artifact to the shared collaboration store."""
        with self._lock:
            self._evidence_store[key] = {
                "key": key,
                "data": data,
                "source": source,
                "timestamp": time.time(),
            }

    def get_evidence(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieves a single evidence artifact by key."""
        with self._lock:
            return self._evidence_store.get(key)

    def get_all_evidence(self) -> Dict[str, Dict[str, Any]]:
        """Returns copy of all evidence artifacts."""
        with self._lock:
            return self._evidence_store.copy()

    def record_findings(
        self,
        subtask_id: str,
        agent_id: str,
        findings: Dict[str, Any],
        duration: float = 0.0,
    ) -> None:
        """Records successful execution findings for a subtask."""
        with self._lock:
            subtask = self.get_subtask(subtask_id)
            subtask.status = SubTaskStatus.COMPLETED
            subtask.assigned_agent_id = agent_id
            subtask.findings = findings
            subtask.duration_seconds = duration
            self._findings_store[subtask_id] = findings

    def record_failure(
        self,
        subtask_id: str,
        agent_id: str,
        error: str,
        duration: float = 0.0,
    ) -> None:
        """Records subtask execution failure."""
        with self._lock:
            subtask = self.get_subtask(subtask_id)
            subtask.status = SubTaskStatus.FAILED
            subtask.assigned_agent_id = agent_id
            subtask.error = error
            subtask.duration_seconds = duration

    def mark_blocked(self, subtask_id: str, reason: str) -> None:
        """Marks a subtask as BLOCKED due to dependency failure."""
        with self._lock:
            subtask = self.get_subtask(subtask_id)
            subtask.status = SubTaskStatus.BLOCKED
            subtask.error = reason

    def get_scoped_context(
        self,
        subtask_id: str,
        agent_role: AgentRole,
    ) -> Dict[str, Any]:
        """
        Builds a scoped context view for a specialized agent.
        
        Guarantees:
        - Includes only relevant evidence specified by `evidence_keys` (or general evidence if empty).
        - Includes findings from completed dependency subtasks (`dependencies`).
        - Does NOT leak unrelated subtask data.
        """
        with self._lock:
            subtask = self.get_subtask(subtask_id)

            # 1. Filter relevant evidence
            scoped_evidence: Dict[str, Any] = {}
            if subtask.evidence_keys:
                for k in subtask.evidence_keys:
                    if k in self._evidence_store:
                        scoped_evidence[k] = self._evidence_store[k]["data"]
            else:
                for k, v in self._evidence_store.items():
                    scoped_evidence[k] = v["data"]

            # 2. Gather prerequisite findings from dependencies
            prereq_findings: Dict[str, Any] = {}
            for dep_id in subtask.dependencies:
                if dep_id in self._findings_store:
                    prereq_findings[dep_id] = self._findings_store[dep_id]

            return {
                "task_id": self.task_id,
                "subtask_id": subtask.subtask_id,
                "title": subtask.title,
                "description": subtask.description,
                "role": agent_role.value if isinstance(agent_role, AgentRole) else str(agent_role),
                "relevant_evidence": scoped_evidence,
                "prerequisite_findings": prereq_findings,
            }

    def get_all_findings(self) -> Dict[str, Dict[str, Any]]:
        """Returns all completed subtask findings (Coordinator view)."""
        with self._lock:
            return self._findings_store.copy()

    def is_all_completed(self) -> bool:
        """Returns True if every registered subtask has reached COMPLETED status."""
        with self._lock:
            if not self._subtasks:
                return False
            return all(st.status == SubTaskStatus.COMPLETED for st in self._subtasks.values())

    def has_failures(self) -> bool:
        """Returns True if any subtask failed or was blocked."""
        with self._lock:
            return any(
                st.status in (SubTaskStatus.FAILED, SubTaskStatus.BLOCKED)
                for st in self._subtasks.values()
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serializes complete collaboration state for audit logging."""
        with self._lock:
            return {
                "task_id": self.task_id,
                "created_at": self.created_at,
                "is_all_completed": self.is_all_completed(),
                "has_failures": self.has_failures(),
                "subtasks": [st.to_dict() for st in self._subtasks.values()],
                "evidence_keys": list(self._evidence_store.keys()),
                "findings_count": len(self._findings_store),
            }
