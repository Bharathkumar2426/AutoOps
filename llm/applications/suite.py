"""suite.py - Unified Application Suite for AutoOps AI.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.4)

Provides:
- AutoOpsAppSuite: Central facade uniting all 5 practical LLM engineering applications:
  1. AILogAnalysisApp (log_analyzer)
  2. AITestFailureAnalysisApp (test_failure)
  3. AIDebuggingAssistantApp (debugging_assistant)
  4. AICodeReviewApp (code_reviewer)
  5. AIPerformanceInvestigationApp (performance_investigator)
"""

from typing import Optional

from .base_app import BaseAutoOpsApp, ApplicationResult, ApplicationError, InsufficientEvidenceError
from .log_analyzer_app import AILogAnalysisApp
from .test_failure_app import AITestFailureAnalysisApp
from .debugging_assistant_app import AIDebuggingAssistantApp
from .code_reviewer_app import AICodeReviewApp
from .performance_investigator_app import AIPerformanceInvestigationApp
from ..providers.manager import ProviderManager, create_default_provider_manager


class AutoOpsAppSuite:
    """
    Unified entry point for all AutoOps LLM engineering applications.
    Manages shared provider configurations, fallback chains, and operational defaults.
    """

    def __init__(
        self,
        provider_manager: Optional[ProviderManager] = None,
        default_provider: Optional[str] = None,
        default_model: Optional[str] = None
    ):
        self.provider_manager = provider_manager or create_default_provider_manager()
        self.default_provider = default_provider
        self.default_model = default_model

        # Initialize the 5 core applications
        self.log_analyzer = AILogAnalysisApp(
            provider_manager=self.provider_manager,
            default_provider=self.default_provider,
            default_model=self.default_model
        )
        self.test_failure = AITestFailureAnalysisApp(
            provider_manager=self.provider_manager,
            default_provider=self.default_provider,
            default_model=self.default_model
        )
        self.debugging_assistant = AIDebuggingAssistantApp(
            provider_manager=self.provider_manager,
            default_provider=self.default_provider,
            default_model=self.default_model
        )
        self.code_reviewer = AICodeReviewApp(
            provider_manager=self.provider_manager,
            default_provider=self.default_provider,
            default_model=self.default_model
        )
        self.performance_investigator = AIPerformanceInvestigationApp(
            provider_manager=self.provider_manager,
            default_provider=self.default_provider,
            default_model=self.default_model
        )

    def set_default_provider(self, provider_name: str):
        """Sets the active default provider across all applications in the suite."""
        self.default_provider = provider_name
        self.log_analyzer.default_provider = provider_name
        self.test_failure.default_provider = provider_name
        self.debugging_assistant.default_provider = provider_name
        self.code_reviewer.default_provider = provider_name
        self.performance_investigator.default_provider = provider_name


def create_default_app_suite() -> AutoOpsAppSuite:
    """Factory creating an AutoOpsAppSuite populated with default provider managers."""
    return AutoOpsAppSuite()
