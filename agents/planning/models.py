"""models.py - Structured Engineering Plan Schemas.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Provides:
- ExecutionStep: A discrete, dependency-tracked planning step.
- EngineeringPlan: Comprehensive, structured engineering plan distinguishing facts from assumptions.
"""

from typing import List, Optional, Dict, Any
from pydantic import Field

from llm.structured.schemas import BaseAutoOpsSchema


class ExecutionStep(BaseAutoOpsSchema):
    """
    A single ordered action within an engineering plan.
    """
    step_number: int = Field(..., ge=1, description="Sequential index of this step.")
    title: str = Field(..., min_length=3, description="Concise action-oriented title.")
    description: str = Field(..., min_length=5, description="Specific details of what to investigate, analyze, or verify.")
    expected_outcome: str = Field(..., min_length=5, description="Concrete verifiable result or artifact produced by this step.")
    required_information: List[str] = Field(default_factory=list, description="Files, logs, or metrics needed.")
    dependencies: List[int] = Field(default_factory=list, description="Step numbers that must complete before this step can begin.")
    potential_risks: List[str] = Field(default_factory=list, description="Known operational or regression risks.")
    associated_tool: Optional[str] = Field(default=None, description="Optional name of registered tool relevant to this step.")
    tool_arguments: Optional[Dict[str, Any]] = Field(default=None, description="Optional arguments for the associated tool.")


class EngineeringPlan(BaseAutoOpsSchema):
    """
    Comprehensive, structured engineering plan produced by an AutoOps agent.
    
    Safety Invariant:
    - Known facts (verified evidence) are strictly separated from working assumptions.
    - Guesses or extrapolations must NEVER be presented as known facts.
    """
    task_understanding: str = Field(
        ...,
        min_length=10,
        description="Comprehensive analysis of the submitted task requirements, scope, and context.",
    )
    main_objective: str = Field(
        ...,
        min_length=5,
        description="Clear, measurable primary engineering objective.",
    )
    relevant_constraints: List[str] = Field(
        default_factory=list,
        description="Preservation, safety, performance, or architectural constraints.",
    )
    known_facts: List[str] = Field(
        default_factory=list,
        description="Directly verified telemetry, observed errors, file paths, or test failures.",
    )
    working_assumptions: List[str] = Field(
        default_factory=list,
        description="Unverified operational hypotheses or working premises to be tested.",
    )
    steps: List[ExecutionStep] = Field(
        ...,
        min_length=1,
        description="Ordered sequence of actionable engineering steps.",
    )
    potential_risks: List[str] = Field(
        default_factory=list,
        description="Potential regressions, performance impacts, or security boundaries.",
    )
    completion_criteria: List[str] = Field(
        ...,
        min_length=1,
        description="Explicit conditions that must be fulfilled to mark the task completed.",
    )
    verification_strategy: str = Field(
        ...,
        min_length=5,
        description="Definitive validation approach (e.g. specific test suites, log verifications).",
    )

    def summary(self) -> str:
        """Returns a high-level summary of the plan."""
        return (
            f"Plan for '{self.main_objective}' with {len(self.steps)} steps, "
            f"{len(self.known_facts)} verified facts, and {len(self.working_assumptions)} assumptions."
        )

    def to_markdown(self) -> str:
        """Formats the engineering plan as clean Markdown."""
        lines = [
            f"### Objective: {self.main_objective}",
            "",
            "#### Task Understanding",
            self.task_understanding,
            "",
        ]

        if self.relevant_constraints:
            lines.extend([
                "#### Constraints",
                *[f"- {c}" for c in self.relevant_constraints],
                "",
            ])

        if self.known_facts:
            lines.extend([
                "#### Known Facts (Verified Evidence)",
                *[f"- {fact}" for fact in self.known_facts],
                "",
            ])

        if self.working_assumptions:
            lines.extend([
                "#### Working Assumptions",
                *[f"- [Assumption] {asm}" for asm in self.working_assumptions],
                "",
            ])

        lines.extend([
            "#### Ordered Execution Steps",
            "",
        ])
        for s in self.steps:
            dep_str = f" *(Depends on: {', '.join(str(d) for d in s.dependencies)})*" if s.dependencies else ""
            lines.append(f"**Step {s.step_number}: {s.title}**{dep_str}")
            lines.append(f"- **Description**: {s.description}")
            lines.append(f"- **Expected Outcome**: {s.expected_outcome}")
            if s.required_information:
                lines.append(f"- **Required Info**: {', '.join(s.required_information)}")
            if s.potential_risks:
                lines.append(f"- **Risks**: {', '.join(s.potential_risks)}")
            lines.append("")

        if self.potential_risks:
            lines.extend([
                "#### Potential Risks & Failure Modes",
                *[f"- {r}" for r in self.potential_risks],
                "",
            ])

        lines.extend([
            "#### Completion Criteria",
            *[f"- [ ] {cc}" for cc in self.completion_criteria],
            "",
            "#### Verification Strategy",
            self.verification_strategy,
        ])

        return "\n".join(lines)
