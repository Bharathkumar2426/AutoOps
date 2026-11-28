"""llm - LLM Fundamentals, Model Registry, Prompt Engineering, Provider Integrations, Application Architecture, and Practical Applications.

AutoOps AI - Phase 6: LLM Engineering (Subphases 6.1, 6.2, 6.3, 6.4)

Provides:
- fundamentals: Concepts, token counting, context window validation, generation config, model registry and selection.
- prompting: Prompting techniques, templates, structured prompt manager, AutoOps prompt templates.
- providers: Common provider interface, OpenAI, Anthropic, Gemini, Ollama adapters, ProviderManager, fallback routing.
- structured: Output parser, JSON validators, and AutoOps structured schemas.
- tools: Safe function calling, tool registry, approval manager, and execution framework.
- conversation: Message structures and token-budget conversation management.
- application: LLMApplicationOrchestrator coordinating workflows.
- applications: Practical LLM applications layer (Log Analysis, Test Failure Analysis, Debugging Assistant, Code Review, Performance Investigation, AutoOpsAppSuite).
- examples: Demonstrations, provider examples, application examples, and suite demo.
"""

from .fundamentals import (
    LLMConcept,
    CONCEPTS_REGISTRY,
    get_concept,
    list_concepts,
    estimate_token_count,
    estimate_message_tokens,
    estimate_total_request_tokens,
    validate_context_window,
    calculate_remaining_context,
    GenerationConfig,
    ModelMetadata,
    ModelRegistry,
    ModelSelector,
)

from .prompting import (
    build_zero_shot_prompt,
    build_few_shot_prompt,
    build_role_prompt,
    build_step_by_step_prompt,
    build_constrained_prompt,
    PromptTemplate,
    PromptTemplateError,
    MissingVariableError,
    StructuredPrompt,
    PromptManager,
    AUTOOPS_PROMPT_TEMPLATES,
    ERROR_LOG_TEMPLATE,
    TEST_FAILURE_TEMPLATE,
    DEBUGGING_SUGGESTION_TEMPLATE,
    CODE_REVIEW_TEMPLATE,
    PERFORMANCE_INVESTIGATION_TEMPLATE,
)

from .providers import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    UsageInfo,
    ChatMessage,
    FinishReason,
    ProviderError,
    AuthenticationError,
    RateLimitError,
    TimeoutError,
    ModelNotFoundError,
    ProviderUnavailableError,
    SDKNotInstalledError,
    InvalidRequestError,
    ProviderConfig,
    mask_secret,
    OpenAIProvider,
    AnthropicProvider,
    GeminiProvider,
    OllamaProvider,
    ProviderManager,
    FallbackError,
    create_default_provider_manager,
)

from .structured import (
    JSONParseError,
    SchemaValidationError,
    parse_json_markdown,
    BaseAutoOpsSchema,
    ErrorAnalysisOutput,
    TestFailureAnalysisOutput,
    DebuggingRecommendationsOutput,
    CodeReviewOutput,
    CodeReviewFinding,
    PerformanceAnalysisOutput,
    StructuredOutputParser,
)

from .tools import (
    ToolParameter,
    ToolDefinition,
    ToolCallRequest,
    ToolCallResult,
    ToolExecutionStatus,
    ToolRegistry,
    ToolRegistrationError,
    ToolAlreadyRegisteredError,
    ToolNotFoundError,
    ToolArgumentError,
    ApprovalStatus,
    ApprovalRecord,
    ApprovalManager,
    ApprovalRequiredError,
    ApprovalDeniedError,
    ToolExecutor,
)

from .conversation import (
    MessageRole,
    ConversationMessage,
    HistoryStrategy,
    ConversationManager,
)

from .application import (
    LLMApplicationOrchestrator,
    OrchestrationResult,
)

from .applications import (
    BaseAutoOpsApp,
    ApplicationResult,
    ApplicationError,
    InsufficientEvidenceError,
    AILogAnalysisApp,
    AITestFailureAnalysisApp,
    AIDebuggingAssistantApp,
    AICodeReviewApp,
    AIPerformanceInvestigationApp,
    AutoOpsAppSuite,
    create_default_app_suite,
)

from .examples import (
    run_all_demonstrations,
    run_all_provider_examples,
    run_all_application_examples,
    run_all_applications_demo,
)

__all__ = [
    # Fundamentals (6.1)
    "LLMConcept",
    "CONCEPTS_REGISTRY",
    "get_concept",
    "list_concepts",
    "estimate_token_count",
    "estimate_message_tokens",
    "estimate_total_request_tokens",
    "validate_context_window",
    "calculate_remaining_context",
    "GenerationConfig",
    "ModelMetadata",
    "ModelRegistry",
    "ModelSelector",
    # Prompting (6.1)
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
    # Providers (6.2)
    "BaseLLMProvider",
    "LLMRequest",
    "LLMResponse",
    "UsageInfo",
    "ChatMessage",
    "FinishReason",
    "ProviderError",
    "AuthenticationError",
    "RateLimitError",
    "TimeoutError",
    "ModelNotFoundError",
    "ProviderUnavailableError",
    "SDKNotInstalledError",
    "InvalidRequestError",
    "ProviderConfig",
    "mask_secret",
    "OpenAIProvider",
    "AnthropicProvider",
    "GeminiProvider",
    "OllamaProvider",
    "ProviderManager",
    "FallbackError",
    "create_default_provider_manager",
    # Structured Outputs (6.3)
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
    # Tools (6.3)
    "ToolParameter",
    "ToolDefinition",
    "ToolCallRequest",
    "ToolCallResult",
    "ToolExecutionStatus",
    "ToolRegistry",
    "ToolRegistrationError",
    "ToolAlreadyRegisteredError",
    "ToolNotFoundError",
    "ToolArgumentError",
    "ApprovalStatus",
    "ApprovalRecord",
    "ApprovalManager",
    "ApprovalRequiredError",
    "ApprovalDeniedError",
    "ToolExecutor",
    # Conversation (6.3)
    "MessageRole",
    "ConversationMessage",
    "HistoryStrategy",
    "ConversationManager",
    # Application (6.3)
    "LLMApplicationOrchestrator",
    "OrchestrationResult",
    # Practical Applications (6.4)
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
    # Examples
    "run_all_demonstrations",
    "run_all_provider_examples",
    "run_all_application_examples",
    "run_all_applications_demo",
]
