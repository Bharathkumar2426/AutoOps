"""prompt_manager.py - Structured Prompt Composition and Chat Message Formatting.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)

Provides structured prompt composition and chat message compilation:
1. StructuredPrompt:
   - System instructions.
   - User instructions.
   - Operational context (logs, diffs, metrics).
   - In-context few-shot demonstration examples.
   - Output format schemas and requirements.
   - Operational safety constraints.
2. Dual rendering targets:
   - to_single_string(): Formatted text suitable for completion models or inspection.
   - to_chat_messages(): Role-delineated list suitable for OpenAI, Anthropic, or Gemini chat APIs.
3. PromptManager: Registry and factory for reusable prompt templates.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict

from .templates import PromptTemplate


@dataclass
class StructuredPrompt:
    """
    Standardized, multi-part prompt payload for engineering assistance.
    """
    system_instruction: str
    user_instruction: str
    context: Optional[str] = None
    examples: List[Dict[str, str]] = field(default_factory=list)
    output_requirements: Optional[str] = None
    constraints: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_single_string(self) -> str:
        """Renders the complete prompt into a single structured string."""
        sections = []

        # System / Role
        if self.system_instruction:
            sections.append(f"### SYSTEM INSTRUCTION\n{self.system_instruction.strip()}")

        # Safety Constraints
        if self.constraints:
            c_text = "\n".join(f"- {c.strip()}" for c in self.constraints)
            sections.append(f"### CONSTRAINTS\n{c_text}")

        # Operational Context
        if self.context:
            sections.append(f"### CONTEXT & TELEMETRY\n{self.context.strip()}")

        # Few-Shot Examples
        if self.examples:
            ex_lines = []
            for i, ex in enumerate(self.examples, 1):
                ex_lines.append(f"Example {i}:")
                ex_lines.append(f"Input: {ex.get('input', '').strip()}")
                ex_lines.append(f"Output: {ex.get('output', '').strip()}\n")
            sections.append(f"### DEMONSTRATION EXAMPLES\n" + "\n".join(ex_lines).strip())

        # Output Requirements
        if self.output_requirements:
            sections.append(f"### OUTPUT REQUIREMENTS\n{self.output_requirements.strip()}")

        # User Instruction
        sections.append(f"### TASK DIRECTIVE\n{self.user_instruction.strip()}")

        return "\n\n".join(sections)

    def to_chat_messages(self) -> List[Dict[str, str]]:
        """
        Compiles the structured prompt into standard role-based chat messages:
        [{"role": "system", "content": ...}, {"role": "user", "content": ...}]
        """
        system_parts = [self.system_instruction.strip()]
        if self.constraints:
            system_parts.append("\nStrict Constraints:\n" + "\n".join(f"- {c.strip()}" for c in self.constraints))
        if self.output_requirements:
            system_parts.append(f"\nOutput Requirements:\n{self.output_requirements.strip()}")

        user_parts = []
        if self.context:
            user_parts.append(f"Context & Evidence:\n{self.context.strip()}\n")
        if self.examples:
            ex_lines = ["Demonstration Examples:"]
            for i, ex in enumerate(self.examples, 1):
                ex_lines.append(f"[Example {i} Input]\n{ex.get('input', '').strip()}")
                ex_lines.append(f"[Example {i} Output]\n{ex.get('output', '').strip()}\n")
            user_parts.append("\n".join(ex_lines))

        user_parts.append(f"Task:\n{self.user_instruction.strip()}")

        return [
            {"role": "system", "content": "\n\n".join(system_parts).strip()},
            {"role": "user", "content": "\n\n".join(user_parts).strip()}
        ]


class PromptManager:
    """
    Registry for managing and rendering reusable prompt templates.
    """

    def __init__(self):
        self._templates: Dict[str, PromptTemplate] = {}

    def register_template(self, name: str, template: PromptTemplate, overwrite: bool = False) -> None:
        """Registers a named PromptTemplate."""
        key = name.lower().strip()
        if key in self._templates and not overwrite:
            raise ValueError(f"Prompt template '{name}' already registered.")
        self._templates[key] = template

    def get_template(self, name: str) -> PromptTemplate:
        """Retrieves a registered PromptTemplate."""
        key = name.lower().strip()
        if key not in self._templates:
            raise KeyError(
                f"Template '{name}' not found. Available: {sorted(list(self._templates.keys()))}"
            )
        return self._templates[key]

    def render_template(self, name: str, **kwargs) -> str:
        """Renders a registered template by name."""
        return self.get_template(name).render(**kwargs)

    def list_templates(self) -> List[str]:
        """Lists all registered template names."""
        return sorted(list(self._templates.keys()))
