"""llm.conversation - Conversation History and Token-Aware Context Management.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- Message structures: MessageRole, ConversationMessage.
- Context management: ConversationManager, HistoryStrategy.
"""

from .history import (
    MessageRole,
    ConversationMessage,
)

from .manager import (
    HistoryStrategy,
    ConversationManager,
)

__all__ = [
    "MessageRole",
    "ConversationMessage",
    "HistoryStrategy",
    "ConversationManager",
]
