"""llm.applications - Practical AutoOps LLM Applications Layer.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.4)

Provides:
- Base architecture: BaseAutoOpsApp, ApplicationResult, ApplicationError, InsufficientEvidenceError.
- Applications:
  1. AILogAnalysisApp (log analysis & triage)
  2. AITestFailureAnalysisApp (test failure diagnosis)
  3. AIDebuggingAssistantApp (debugging guidance & hypothesis formulating)
  4. AICodeReviewApp (automated code diff & security review)
  5. AIPerformanceInvestigationApp (performance bottleneck diagnosis)
- Suite: AutoOpsAppSuite, create_default_app_suite.
"""

from .base_app import (
    BaseAutoOpsApp,
    ApplicationResult,
    ApplicationError,
    InsufficientEvidenceError,
)

from .log_analyzer_app import (
    AILogAnalysisApp,
)

from .test_failure_app import (
    AITestFailureAnalysisApp,
)

from .debugging_assistant_app import (
    AIDebuggingAssistantApp,
)

from .code_reviewer_app import (
    AICodeReviewApp,
)

from .performance_investigator_app import (
    AIPerformanceInvestigationApp,
)

from .suite import (
    AutoOpsAppSuite,
    create_default_app_suite,
)

__all__ = [
    "BaseAutoOpsApp",
    "ApplicationResult",
    "ApplicationError",
    "InsufficientEvidenceError",
    "AILogAnalysisApp",
    "AITestFailureAnalysisApp",
    "AIDebuggingAssistantApp",
    "AICodeReviewApp",
    "AIPerformanceInvestigationApp",
    "AutoOpsAppSuite",
    "create_default_app_suite",
]
