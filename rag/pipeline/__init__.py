"""rag.pipeline - Retrieval-Augmented Generation Pipeline Layer.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphase 7.4)

Provides:
- RAGResponse: Standardized evidence-grounded response container.
- ContextBuilder: Evidence formatting, security boundaries, and context budget management.
- RAGPromptBuilder: Safe engineering prompt template construction.
- RAGPipeline: End-to-end RAG orchestration with LLM integration and fallback mock.
- DeterministicMockLLMProvider: Offline mock provider for testing and offline execution.
"""

from .models import RAGResponse
from .context_builder import ContextBuilder
from .prompt_builder import RAGPromptBuilder
from .pipeline import RAGPipeline, DeterministicMockLLMProvider

__all__ = [
    "RAGResponse",
    "ContextBuilder",
    "RAGPromptBuilder",
    "RAGPipeline",
    "DeterministicMockLLMProvider",
]
