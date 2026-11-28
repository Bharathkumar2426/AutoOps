"""llm.structured - Structured LLM Outputs and Schema Validation.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Provides:
- Output parser: StructuredOutputParser, parse_json_markdown.
- Exceptions: JSONParseError, SchemaValidationError.
- Schemas: ErrorAnalysisOutput, TestFailureAnalysisOutput, DebuggingRecommendationsOutput,
  CodeReviewOutput, CodeReviewFinding, PerformanceAnalysisOutput.
"""

from .validators import (
    JSONParseError,
    SchemaValidationError,
    parse_json_markdown,
)

from .schemas import (
    BaseAutoOpsSchema,
    ErrorAnalysisOutput,
    TestFailureAnalysisOutput,
    DebuggingRecommendationsOutput,
    CodeReviewOutput,
    CodeReviewFinding,
    PerformanceAnalysisOutput,
)

from .output_parser import (
    StructuredOutputParser,
)

__all__ = [
    "JSONParseError",
    "SchemaValidationError",
    "parse_json_markdown",
    "BaseAutoOpsSchema",
    "ErrorAnalysisOutput",
    "TestFailureAnalysisOutput",
    "DebuggingRecommendationsOutput",
    "CodeReviewOutput",
    "CodeReviewFinding",
    "PerformanceAnalysisOutput",
    "StructuredOutputParser",
]
