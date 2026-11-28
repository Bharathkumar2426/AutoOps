"""history.py - Conversation Message Representation and Roles.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- MessageRole: Canonical roles (system, user, assistant, tool).
- ConversationMessage: Rich message structure supporting text content, tool calls, tool results, and metadata.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import enum

from ..providers.base import ChatMessage


class MessageRole(str, enum.Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class ConversationMessage:
    """Represents a validated message in a multi-turn conversation."""
    role: str
    content: str
    name: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.role = self.role.strip().lower()
        if not self.content and not self.tool_calls:
            raise ValueError("Message must have non-empty content or tool_calls.")

    def to_chat_message(self) -> ChatMessage:
        """Converts to provider-level ChatMessage representation."""
        return ChatMessage(role=self.role, content=self.content, name=self.name)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name:
            d["name"] = self.name
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.metadata:
            d["metadata"] = self.metadata
        return d
