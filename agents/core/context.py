"""context.py - Agent Context Accumulation and Budget Management.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Provides:
- AgentContext: Context container composing with ConversationManager from Phase 6.
- Manages evidence, constraints, history, and token budget without duplicating conversation management.
- Demarcates untrusted repository artifacts and logs.
"""

from typing import Dict, Any, List, Optional
import time

from llm.conversation.manager import ConversationManager, HistoryStrategy
from llm.conversation.history import ConversationMessage, MessageRole
from llm.fundamentals.token_utils import estimate_message_tokens
from .task import AgentTask, TaskConstraint


class AgentContext:
    """
    Context manager for an AutoOps engineering agent.
    
    Composes with the existing Phase 6 ConversationManager to maintain single-source
    token tracking and context pruning.
    """

    def __init__(
        self,
        max_context_tokens: int = 4096,
        strategy: HistoryStrategy = HistoryStrategy.TOKEN_BUDGET,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.conversation_manager = ConversationManager(
            max_context_tokens=max_context_tokens,
            strategy=strategy,
        )
        self.task: Optional[AgentTask] = None
        self.evidence: Dict[str, Dict[str, Any]] = {}
        self.metadata: Dict[str, Any] = {}

    def set_task(self, task: AgentTask, clear_evidence: bool = False) -> None:
        """Sets the active task and initializes conversation turns."""
        if clear_evidence or (self.task and self.task.task_id != task.task_id):
            self.evidence.clear()
        self.task = task
        self.conversation_manager.clear()

        # Add initial user task instruction
        task_prompt = self._build_initial_task_prompt(task)
        self.conversation_manager.add_user_message(
            content=task_prompt,
            task_id=task.task_id,
            priority=task.priority.value,
        )

    def _build_initial_task_prompt(self, task: AgentTask) -> str:
        """Constructs the initial task prompt including objectives and constraints."""
        lines = [
            f"TASK: {task.description}",
            f"OBJECTIVE: {task.objective}",
        ]

        if task.constraints:
            lines.append("CONSTRAINTS:")
            for c in task.constraints:
                hard_tag = "[HARD]" if c.is_hard else "[SOFT]"
                lines.append(f"- {hard_tag} {c.name}: {c.description}")

        if task.context_hints:
            lines.append("CONTEXT HINTS & OBSERVATIONS:")
            for k, v in task.context_hints.items():
                lines.append(f"- {k}: {v}")

        return "\n".join(lines)

    def add_evidence(
        self,
        key: str,
        content: str,
        source: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Records verified or untrusted repository evidence (logs, code chunks, test traces).
        Evidence is safely demarcated with XML tags when serialized to prompts.
        """
        self.evidence[key] = {
            "content": content,
            "source": source,
            "metadata": metadata or {},
            "added_at": time.time(),
        }

    def add_assistant_turn(self, content: str, **metadata: Any) -> None:
        """Records an assistant response in conversation history."""
        self.conversation_manager.add_assistant_message(content, **metadata)

    def add_user_turn(self, content: str, **metadata: Any) -> None:
        """Records an additional user follow-up turn."""
        self.conversation_manager.add_user_message(content, **metadata)

    def get_evidence_blocks(self) -> List[str]:
        """Returns demarcated evidence strings safe from injection."""
        blocks: List[str] = []
        for key, item in self.evidence.items():
            src_attr = f' source="{item["source"]}"' if item["source"] else ""
            block = (
                f'<evidence_artifact id="{key}"{src_attr}>\n'
                f'{item["content"]}\n'
                f'</evidence_artifact>'
            )
            blocks.append(block)
        return blocks

    def get_token_count(self) -> int:
        """Returns the current estimated token count across all messages."""
        return self.conversation_manager.estimate_total_tokens()

    def get_context_messages(self, token_budget: Optional[int] = None) -> List[Any]:
        """Returns pruned messages respecting token budget via ConversationManager."""
        return self.conversation_manager.get_context_messages(token_budget=token_budget)

    def clear(self) -> None:
        """Resets all context, evidence, and conversation turns."""
        self.task = None
        self.evidence.clear()
        self.conversation_manager.clear()
        self.metadata.clear()
