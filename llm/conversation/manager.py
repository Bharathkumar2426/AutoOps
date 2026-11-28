"""manager.py - Context-Window-Aware Conversation Management.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- ConversationManager: In-memory conversation tracker with token budget management.
- HistoryStrategy: Truncation policies (ALL, TOKEN_BUDGET, SLIDING_WINDOW).
- Reuses Phase 6.1 token estimation to prevent context window overflow without external network calls.
"""

from typing import List, Optional, Dict, Any
import enum

from .history import ConversationMessage, MessageRole
from ..providers.base import ChatMessage
from ..fundamentals.token_utils import estimate_message_tokens


class HistoryStrategy(str, enum.Enum):
    ALL = "all"
    TOKEN_BUDGET = "token_budget"
    SLIDING_WINDOW = "sliding_window"


class ConversationManager:
    """
    Manages in-memory conversation history with token-budget awareness and smart pruning.
    """

    def __init__(
        self,
        max_context_tokens: int = 4096,
        strategy: HistoryStrategy = HistoryStrategy.TOKEN_BUDGET,
        max_messages: int = 50
    ):
        self.max_context_tokens = max_context_tokens
        self.strategy = strategy
        self.max_messages = max_messages
        self._messages: List[ConversationMessage] = []

    def add_message(self, message: ConversationMessage) -> "ConversationManager":
        """Adds a pre-constructed ConversationMessage."""
        self._messages.append(message)
        return self

    def add_system_message(self, content: str, **metadata) -> "ConversationManager":
        """Adds or updates a top-level system instruction message."""
        msg = ConversationMessage(role=MessageRole.SYSTEM.value, content=content, metadata=metadata)
        self._messages.append(msg)
        return self

    def add_user_message(self, content: str, **metadata) -> "ConversationManager":
        """Adds a user turn."""
        msg = ConversationMessage(role=MessageRole.USER.value, content=content, metadata=metadata)
        self._messages.append(msg)
        return self

    def add_assistant_message(
        self,
        content: str,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        **metadata
    ) -> "ConversationManager":
        """Adds an assistant response turn."""
        msg = ConversationMessage(
            role=MessageRole.ASSISTANT.value,
            content=content,
            tool_calls=tool_calls,
            metadata=metadata
        )
        self._messages.append(msg)
        return self

    def add_tool_result(
        self,
        tool_call_id: str,
        tool_name: str,
        content: str,
        **metadata
    ) -> "ConversationManager":
        """Adds a tool result message tied to a specific tool_call_id."""
        msg = ConversationMessage(
            role=MessageRole.TOOL.value,
            content=content,
            name=tool_name,
            tool_call_id=tool_call_id,
            metadata=metadata
        )
        self._messages.append(msg)
        return self

    def clear(self):
        """Clears all conversation messages."""
        self._messages.clear()

    def get_history(self) -> List[ConversationMessage]:
        """Returns the complete, unpruned message history."""
        return self._messages.copy()

    def message_count(self) -> int:
        return len(self._messages)

    def estimate_total_tokens(self) -> int:
        """Estimates total tokens across all messages currently in history."""
        chat_msgs = [m.to_chat_message().to_dict() for m in self._messages]
        return estimate_message_tokens(chat_msgs)

    def get_context_messages(self, token_budget: Optional[int] = None) -> List[ChatMessage]:
        """
        Retrieves messages pruned to respect context constraints:
        1. Always preserves top-level SYSTEM message(s).
        2. Always preserves the most recent message (current user or assistant prompt).
        3. Prunes oldest intermediate messages if total tokens exceed token_budget.
        """
        if not self._messages:
            return []

        budget = token_budget or self.max_context_tokens

        if self.strategy == HistoryStrategy.ALL:
            return [m.to_chat_message() for m in self._messages]

        # Separate system messages from conversational history
        system_msgs: List[ConversationMessage] = []
        dialogue_msgs: List[ConversationMessage] = []

        for m in self._messages:
            if m.role == MessageRole.SYSTEM.value:
                system_msgs.append(m)
            else:
                dialogue_msgs.append(m)

        # Sliding window strategy (message count based)
        if self.strategy == HistoryStrategy.SLIDING_WINDOW:
            if len(dialogue_msgs) > self.max_messages:
                dialogue_msgs = dialogue_msgs[-self.max_messages:]
            all_selected = system_msgs + dialogue_msgs
            return [m.to_chat_message() for m in all_selected]

        # TOKEN_BUDGET strategy
        selected_dialogue: List[ConversationMessage] = []

        # System message tokens baseline
        sys_dicts = [m.to_chat_message().to_dict() for m in system_msgs]
        current_tokens = estimate_message_tokens(sys_dicts) if sys_dicts else 0

        # Work backwards from newest dialogue message to oldest
        for m in reversed(dialogue_msgs):
            m_dict = [m.to_chat_message().to_dict()]
            m_tokens = estimate_message_tokens(m_dict)
            if current_tokens + m_tokens <= budget or not selected_dialogue:
                selected_dialogue.insert(0, m)
                current_tokens += m_tokens
            else:
                # Exceeded budget, stop including older messages
                break

        final_msgs = system_msgs + selected_dialogue
        return [m.to_chat_message() for m in final_msgs]
