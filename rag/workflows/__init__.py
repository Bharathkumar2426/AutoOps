"""rag.workflows - Specialized Engineering RAG Workflows.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphases 7.4 & 7.5)

Provides:
- BaseRAGWorkflow: Base class connecting specialized workflows to RAGPipeline.
- LogInvestigationWorkflow: Workflow for log and runtime error triage.
- CodeUnderstandingWorkflow: Workflow for codebase architecture and function explanation.
- TestFailureInvestigationWorkflow: Workflow for test failure root-cause analysis.
- DebuggingAssistantWorkflow: Knowledge-grounded debugging assistant synthesizing project context.
"""

from .base import BaseRAGWorkflow
from .log_investigation import LogInvestigationWorkflow
from .code_understanding import CodeUnderstandingWorkflow
from .test_failure import TestFailureInvestigationWorkflow
from .debugging_assistant import DebuggingAssistantWorkflow

__all__ = [
    "BaseRAGWorkflow",
    "LogInvestigationWorkflow",
    "CodeUnderstandingWorkflow",
    "TestFailureInvestigationWorkflow",
    "DebuggingAssistantWorkflow",
]
