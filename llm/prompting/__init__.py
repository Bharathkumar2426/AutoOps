"""llm/prompting - Reusable Prompt Engineering, Templates, and AutoOps Prompt Catalog.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)
"""

from .techniques import (
    build_zero_shot_prompt,
    build_few_shot_prompt,
    build_role_prompt,
    build_step_by_step_prompt,
    build_constrained_prompt,
)
from .templates import (
    PromptTemplate,
    PromptTemplateError,
    MissingVariableError,
)
from .prompt_manager import (
    StructuredPrompt,
    PromptManager,
)
from .autoops_prompts import (
    AUTOOPS_PROMPT_TEMPLATES,
    ERROR_LOG_TEMPLATE,
    TEST_FAILURE_TEMPLATE,
    DEBUGGING_SUGGESTION_TEMPLATE,
    CODE_REVIEW_TEMPLATE,
    PERFORMANCE_INVESTIGATION_TEMPLATE,
)

__all__ = [
    "build_zero_shot_prompt",
    "build_few_shot_prompt",
    "build_role_prompt",
    "build_step_by_step_prompt",
    "build_constrained_prompt",
    "PromptTemplate",
    "PromptTemplateError",
    "MissingVariableError",
    "StructuredPrompt",
    "PromptManager",
    "AUTOOPS_PROMPT_TEMPLATES",
    "ERROR_LOG_TEMPLATE",
    "TEST_FAILURE_TEMPLATE",
    "DEBUGGING_SUGGESTION_TEMPLATE",
    "CODE_REVIEW_TEMPLATE",
    "PERFORMANCE_INVESTIGATION_TEMPLATE",
]
