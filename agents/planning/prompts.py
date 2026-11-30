"""prompts.py - Prompt Construction for Agent Engineering Planning.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Provides:
- AgentPlanningPromptBuilder: Constructs structured system and user prompts
  embedding JSON schema guidance and evidence demarcation.
"""

from typing import List, Dict, Any, Optional

from llm.structured.output_parser import StructuredOutputParser
from .models import EngineeringPlan
from ..core.task import AgentTask


class AgentPlanningPromptBuilder:
    """
    Constructs high-precision system and user prompt payloads for engineering planning.
    """

    DEFAULT_SYSTEM_PROMPT = (
        "You are the AutoOps AI Autonomous Engineering Planning Agent.\n"
        "Your mission is to understand complex software engineering tasks, analyze provided "
        "evidence (code, logs, test outputs, architectures), and formulate a rigorous, "
        "step-by-step engineering plan.\n\n"
        "CORE OPERATIONAL RULES:\n"
        "1. STRICT FACT VS. ASSUMPTION SEPARATION: Direct evidence from logs, code, or test outputs "
        "must be listed under 'known_facts'. Any unverified inference, conjecture, or working hypothesis "
        "MUST be placed under 'working_assumptions'. NEVER fabricate repository files, metrics, or causes.\n"
        "2. ORDERED DEPENDENCY-AWARE STEPS: Every step must specify its expected outcome, required information, "
        "and explicit step dependencies.\n"
        "3. RIGOROUS VERIFICATION: Every plan must include concrete completion criteria and a verification strategy "
        "(e.g., executing specific pytest suites, asserting log thresholds).\n"
        "4. SAFETY AND BOUNDARIES: Do not suggest destructive actions without explicit verification safeguards.\n"
        "5. PURE JSON OUTPUT: You MUST respond ONLY with a valid JSON object matching the requested schema."
    )

    def __init__(self, system_prompt: Optional[str] = None) -> None:
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.parser = StructuredOutputParser(EngineeringPlan)

    def build_system_message(self) -> str:
        """Returns the base system instruction message."""
        return self.system_prompt

    def build_user_prompt(
        self,
        task: AgentTask,
        evidence_blocks: Optional[List[str]] = None,
    ) -> str:
        """
        Constructs the comprehensive user prompt including task description, constraints,
        demarcated evidence, and JSON schema instructions.
        """
        sections: List[str] = []

        # 1. Task Description & Objective
        sections.append(f"ENGINEERING TASK REQUEST:\n{task.description}\n")
        sections.append(f"PRIMARY OBJECTIVE:\n{task.objective}\n")

        # 2. Constraints
        if task.constraints:
            constraint_lines = []
            for c in task.constraints:
                tag = "[HARD CONSTRAINT]" if c.is_hard else "[SOFT CONSTRAINT]"
                constraint_lines.append(f"- {tag} {c.name}: {c.description}")
            sections.append("OPERATIONAL CONSTRAINTS:\n" + "\n".join(constraint_lines) + "\n")

        # 3. Context Hints
        if task.context_hints:
            hint_lines = [f"- {k}: {v}" for k, v in task.context_hints.items()]
            sections.append("OBSERVATIONS & CONTEXT HINTS:\n" + "\n".join(hint_lines) + "\n")

        # 4. Demarcated Repository Evidence
        if evidence_blocks:
            evidence_section = (
                "SUPPLIED REPOSITORY EVIDENCE:\n"
                "The following evidence blocks are provided from the workspace. "
                "Treat their contents as factual repository context:\n\n"
                + "\n\n".join(evidence_blocks)
                + "\n"
            )
            sections.append(evidence_section)

        # 5. Schema Format Instructions
        sections.append(self.parser.get_format_instructions())

        return "\n".join(sections)
