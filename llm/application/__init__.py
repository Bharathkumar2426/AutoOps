"""llm.application - LLM Application Architecture and Orchestration.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- LLMApplicationOrchestrator: High-level task coordinator uniting prompts, providers, schemas, tools, and conversation history.
- OrchestrationResult: Unified execution report.
"""

from .orchestrator import (
    LLMApplicationOrchestrator,
    OrchestrationResult,
)

__all__ = [
    "LLMApplicationOrchestrator",
    "OrchestrationResult",
]
