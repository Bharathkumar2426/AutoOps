"""messages.py - Structured Agent-to-Agent Communication Protocols.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.3)

Provides:
- MessageType: Enumeration of collaboration message types (assignment, progress, findings, completion, failure).
- AgentMessage: Validated, structured communication envelope between agents.
- MessageBus: Thread-safe in-memory message routing, filtering, and audit log.
- MessageValidationError: Raised on invalid message payloads.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import enum
import time
import uuid
import threading

from ..core.identity import AgentRole


class MessageType(str, enum.Enum):
    """Types of messages exchanged between specialized engineering agents."""
    TASK_ASSIGNMENT = "task_assignment"
    PROGRESS_UPDATE = "progress_update"
    FINDINGS = "findings"
    COMPLETION = "completion"
    FAILURE = "failure"


class MessageValidationError(ValueError):
    """Raised when an AgentMessage fails structural or identity validation."""
    pass


@dataclass
class AgentMessage:
    """
    Validated structured message exchanged between AutoOps agents.
    
    Guarantees:
    - Explicit sender and receiver identities and roles.
    - Strict association with parent task_id to prevent cross-task context leakage.
    - Timestamped and audit-ready payload.
    """
    task_id: str
    sender_id: str
    sender_role: AgentRole
    receiver_id: str
    receiver_role: AgentRole
    message_type: MessageType
    content: Dict[str, Any]
    subtask_id: Optional[str] = None
    message_id: str = field(default_factory=lambda: f"msg_{uuid.uuid4().hex[:8]}")
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validates all required fields and invariants."""
        if not self.task_id or not str(self.task_id).strip():
            raise MessageValidationError("AgentMessage 'task_id' cannot be empty.")
        if not self.sender_id or not str(self.sender_id).strip():
            raise MessageValidationError("AgentMessage 'sender_id' cannot be empty.")
        if not self.receiver_id or not str(self.receiver_id).strip():
            raise MessageValidationError("AgentMessage 'receiver_id' cannot be empty.")

        if not isinstance(self.sender_role, AgentRole):
            try:
                self.sender_role = AgentRole(str(self.sender_role))
            except ValueError:
                raise MessageValidationError(f"Invalid sender_role: {self.sender_role}")

        if not isinstance(self.receiver_role, AgentRole):
            try:
                self.receiver_role = AgentRole(str(self.receiver_role))
            except ValueError:
                raise MessageValidationError(f"Invalid receiver_role: {self.receiver_role}")

        if not isinstance(self.message_type, MessageType):
            try:
                self.message_type = MessageType(str(self.message_type))
            except ValueError:
                raise MessageValidationError(f"Invalid message_type: {self.message_type}")

        if not isinstance(self.content, dict):
            raise MessageValidationError("AgentMessage 'content' must be a dictionary.")

    def to_dict(self) -> Dict[str, Any]:
        """Serializes message to dictionary."""
        return {
            "message_id": self.message_id,
            "task_id": self.task_id,
            "subtask_id": self.subtask_id,
            "sender_id": self.sender_id,
            "sender_role": self.sender_role.value if isinstance(self.sender_role, AgentRole) else str(self.sender_role),
            "receiver_id": self.receiver_id,
            "receiver_role": self.receiver_role.value if isinstance(self.receiver_role, AgentRole) else str(self.receiver_role),
            "message_type": self.message_type.value if isinstance(self.message_type, MessageType) else str(self.message_type),
            "content": dict(self.content),
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentMessage":
        """Reconstructs AgentMessage from dictionary with validation."""
        return cls(
            task_id=data.get("task_id", ""),
            sender_id=data.get("sender_id", ""),
            sender_role=AgentRole(data.get("sender_role", AgentRole.GENERAL_ENGINEER.value)),
            receiver_id=data.get("receiver_id", ""),
            receiver_role=AgentRole(data.get("receiver_role", AgentRole.GENERAL_ENGINEER.value)),
            message_type=MessageType(data.get("message_type", MessageType.PROGRESS_UPDATE.value)),
            content=data.get("content", {}),
            subtask_id=data.get("subtask_id"),
            message_id=data.get("message_id", f"msg_{uuid.uuid4().hex[:8]}"),
            timestamp=data.get("timestamp", time.time()),
            metadata=data.get("metadata", {}),
        )


class MessageBus:
    """
    Thread-safe in-memory message bus routing messages between collaborating agents.
    
    Guarantees:
    - Scoped message retrieval by task_id preventing cross-task leakage.
    - Immutable audit trail of all exchanged messages.
    """

    def __init__(self) -> None:
        self._messages: List[AgentMessage] = []
        self._lock = threading.RLock()

    def send(self, message: AgentMessage) -> None:
        """Sends and logs a validated message on the bus."""
        message.validate()
        with self._lock:
            self._messages.append(message)

    def get_messages_for_task(self, task_id: str) -> List[AgentMessage]:
        """Returns all messages associated with a specific task_id."""
        with self._lock:
            return [m for m in self._messages if m.task_id == task_id]

    def get_messages_for_agent(
        self,
        agent_id: str,
        task_id: Optional[str] = None,
    ) -> List[AgentMessage]:
        """Returns messages received by or addressed to a specific agent."""
        with self._lock:
            return [
                m for m in self._messages
                if (m.receiver_id == agent_id or m.sender_id == agent_id)
                and (task_id is None or m.task_id == task_id)
            ]

    def get_audit_log(self, task_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns serialized audit log of messages, optionally filtered by task_id."""
        with self._lock:
            msgs = [m for m in self._messages if task_id is None or m.task_id == task_id]
            return [m.to_dict() for m in msgs]

    def clear(self) -> None:
        """Clears the message bus history."""
        with self._lock:
            self._messages.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._messages)
