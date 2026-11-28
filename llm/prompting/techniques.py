"""techniques.py - Prompt Engineering Techniques and Demonstration Builders.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)

Provides implementations of fundamental prompt engineering patterns:
1. Zero-shot Prompting: Direct instruction without task demonstrations.
2. Few-shot Prompting: In-context learning via exemplary input-output demonstrations.
3. Role-based Prompting: Establishes domain persona (e.g. Senior Site Reliability Engineer).
4. Instruction-based Prompting: Explicit task directives with clear boundaries.
5. Contextual Grounding: Injects runtime logs, code snippets, and environment facts.
6. Step-by-step Task Decomposition: Structured sequential reasoning stages.
7. Output-Format Constraints: Schema enforcement (JSON, Markdown tables).
8. Negative Constraints: Explicit prohibitions (e.g., "Do not invent unverified causes").
"""

from typing import List, Dict, Any, Optional


def build_zero_shot_prompt(
    instruction: str,
    input_text: str
) -> str:
    """Builds a direct zero-shot prompt."""
    return f"{instruction.strip()}\n\nInput:\n{input_text.strip()}"


def build_few_shot_prompt(
    instruction: str,
    examples: List[Dict[str, str]],
    query: str
) -> str:
    """
    Builds a few-shot prompt with exemplary input-output demonstrations.

    Parameters:
    -----------
    instruction: str
        High-level task directive.
    examples: List[Dict[str, str]]
        List of dicts each containing 'input' and 'output' keys.
    query: str
        The active query to be evaluated.
    """
    lines = [instruction.strip(), ""]
    for i, ex in enumerate(examples, 1):
        lines.append(f"Example {i}:")
        lines.append(f"Input: {ex.get('input', '').strip()}")
        lines.append(f"Output: {ex.get('output', '').strip()}")
        lines.append("")

    lines.append("Now perform the task for the following input:")
    lines.append(f"Input: {query.strip()}")
    lines.append("Output:")
    return "\n".join(lines)


def build_role_prompt(
    role: str,
    task: str,
    context: Optional[str] = None
) -> str:
    """Builds a role-conditioned prompt."""
    lines = [f"You are a {role.strip()}."]
    if context:
        lines.append(f"Context:\n{context.strip()}")
    lines.append(f"Task:\n{task.strip()}")
    return "\n\n".join(lines)


def build_step_by_step_prompt(
    task: str,
    steps: List[str],
    input_data: str
) -> str:
    """Builds a step-by-step decomposed prompt."""
    lines = [task.strip(), "", "Follow these steps in exact order:"]
    for i, s in enumerate(steps, 1):
        lines.append(f"{i}. {s.strip()}")
    lines.append("")
    lines.append(f"Data to Analyze:\n{input_data.strip()}")
    return "\n".join(lines)


def build_constrained_prompt(
    instruction: str,
    input_data: str,
    constraints: List[str],
    output_format: Optional[str] = None
) -> str:
    """
    Builds an instruction prompt with explicit constraints and output format requirements.
    """
    lines = [instruction.strip(), ""]
    if constraints:
        lines.append("Strict Constraints:")
        for c in constraints:
            lines.append(f"- {c.strip()}")
        lines.append("")

    if output_format:
        lines.append(f"Output Format:\n{output_format.strip()}\n")

    lines.append(f"Input Data:\n{input_data.strip()}")
    return "\n".join(lines)
