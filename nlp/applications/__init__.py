"""nlp/applications - Practical NLP Applications for Software Engineering.

AutoOps AI - Phase 5: NLP & Transformers (Subphase 5.8)

Provides practical operational intelligence capabilities:
- AdaptiveLogClassifier: Multi-model log classification adapter.
- ErrorAnalyzer & ErrorAnalysisResult: Technical evidence extraction & diagnosis.
- ErrorSimilaritySearch: TF-IDF & lexical historical incident retrieval.
- NLPLogSearchEngine: Relevance-ranked searchable log collection.
- ErrorPrioritizer & PrioritizationResult: Evidence-based triage prioritizer.
- AutoOpsNLPPipeline: Unified orchestration pipeline.
- NLPReportGenerator: Structured incident report generation and serialization.
"""

from .log_classifier import AdaptiveLogClassifier
from .error_analyzer import ErrorAnalyzer, ErrorAnalysisResult
from .similarity_search import ErrorSimilaritySearch
from .nlp_log_search import NLPLogSearchEngine
from .error_prioritizer import ErrorPrioritizer, PrioritizationResult
from .nlp_pipeline import AutoOpsNLPPipeline
from .report_generator import NLPReportGenerator

__all__ = [
    "AdaptiveLogClassifier",
    "ErrorAnalyzer",
    "ErrorAnalysisResult",
    "ErrorSimilaritySearch",
    "NLPLogSearchEngine",
    "ErrorPrioritizer",
    "PrioritizationResult",
    "AutoOpsNLPPipeline",
    "NLPReportGenerator",
]
