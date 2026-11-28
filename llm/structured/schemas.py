"""schemas.py - AutoOps Structured Output Schemas.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides standardized Pydantic models for structured engineering triage:
1. ErrorAnalysisOutput
2. TestFailureAnalysisOutput
3. DebuggingRecommendationsOutput
4. CodeReviewOutput
5. PerformanceAnalysisOutput

Design:
- Strict typing and missing field detection.
- Prohibits presenting speculative hypotheses as confirmed root causes.
- Safe handling of unexpected additional fields (extra='ignore').
"""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field, ConfigDict, field_validator


class BaseAutoOpsSchema(BaseModel):
    """Base class for all AutoOps structured output schemas."""
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


# ==============================================================================
# 1. Error Analysis Schema
# ==============================================================================

class ErrorAnalysisOutput(BaseAutoOpsSchema):
    """Structured operational incident and error log analysis."""
    error_summary: str = Field(
        ...,
        description="Concise description of the primary observed failure or exception."
    )
    observed_evidence: List[str] = Field(
        ...,
        min_length=1,
        description="Concrete, verifiable telemetry facts (stack traces, exit codes, hostnames, timestamps)."
    )
    possible_explanations: List[str] = Field(
        ...,
        min_length=1,
        description="Plausible operational hypotheses ranked by likelihood. Guesses must not be stated as confirmed root causes."
    )
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = Field(
        "MEDIUM",
        description="Confidence level in the identified candidate explanations."
    )
    uncertainty_notes: Optional[str] = Field(
        None,
        description="Explicit caveats regarding missing telemetry or unverified assumptions."
    )
    suggested_investigation_steps: List[str] = Field(
        ...,
        min_length=1,
        description="Actionable, non-destructive commands or queries to isolate the true cause."
    )


# ==============================================================================
# 2. Test Failure Analysis Schema
# ==============================================================================

class TestFailureAnalysisOutput(BaseAutoOpsSchema):
    """Structured unit or regression test failure diagnosis."""
    __test__ = False
    test_name: str = Field(
        ...,
        description="Identifier or path of the failing test (e.g. tests.test_worker.test_retry)."
    )
    failure_summary: str = Field(
        ...,
        description="Summary of the failure condition (e.g. AssertionError, Timeout, Exception)."
    )
    error_details: str = Field(
        ...,
        description="Exact assertion difference (expected vs actual) or traceback snippet."
    )
    possible_causes: List[str] = Field(
        ...,
        min_length=1,
        description="Potential triggers (recent diff regression, stale mock, concurrency race)."
    )
    suggested_debugging_steps: List[str] = Field(
        ...,
        min_length=1,
        description="Concrete steps to reproduce, debug, or verify the fix."
    )


# ==============================================================================
# 3. Debugging Recommendations Schema
# ==============================================================================

class DebuggingRecommendationsOutput(BaseAutoOpsSchema):
    """Structured remediation and debugging plan."""
    problem_description: str = Field(
        ...,
        description="Clear summary of the bug or defect under investigation."
    )
    recommended_action: str = Field(
        ...,
        description="Primary recommended investigative or corrective step."
    )
    reason: str = Field(
        ...,
        description="Technical justification for this specific recommendation."
    )
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        ...,
        description="Assessed risk of the action to system stability or data integrity."
    )
    verification_steps: List[str] = Field(
        ...,
        min_length=1,
        description="Specific tests or metric checks required to confirm the fix safely."
    )


# ==============================================================================
# 4. Code Review Summary Schema
# ==============================================================================

class CodeReviewFinding(BaseAutoOpsSchema):
    """Individual code review finding or defect report."""
    severity: Literal["CRITICAL", "MAJOR", "MINOR", "INFO"] = Field(
        ...,
        description="Severity classification of the finding."
    )
    file_or_location: str = Field(
        ...,
        description="File path and line number or function name (e.g. services/db.py:42)."
    )
    explanation: str = Field(
        ...,
        description="Detailed explanation of the issue, vulnerability, or performance penalty."
    )
    suggested_improvement: str = Field(
        ...,
        description="Targeted recommendation or refactored code example."
    )


class CodeReviewOutput(BaseAutoOpsSchema):
    """Complete code review summary report."""
    overall_summary: str = Field(
        ...,
        description="Executive summary of the pull request or code diff quality and readiness."
    )
    findings: List[CodeReviewFinding] = Field(
        default_factory=list,
        description="List of specific code findings."
    )


# ==============================================================================
# 5. Performance Analysis Schema
# ==============================================================================

class PerformanceAnalysisOutput(BaseAutoOpsSchema):
    """Structured performance and latency bottleneck diagnosis."""
    observed_performance_issue: str = Field(
        ...,
        description="Description of the performance symptom (e.g. p99 latency spike, memory leak)."
    )
    available_evidence: List[str] = Field(
        ...,
        min_length=1,
        description="Supporting metrics, CPU profiles, query execution times, or GC logs."
    )
    possible_bottleneck: str = Field(
        ...,
        description="Suspected bottleneck subsystem (e.g. DB connection contention, lock wait)."
    )
    suggested_measurement: str = Field(
        ...,
        description="Specific instrumentation, metric, or profiling tool to measure the bottleneck."
    )
    recommended_investigation: List[str] = Field(
        ...,
        min_length=1,
        description="Targeted steps to validate the bottleneck without impacting production traffic."
    )
