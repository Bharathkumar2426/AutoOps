"""llm/examples - Practical Demonstrations and Integration Examples.

AutoOps AI - Phase 6: LLM Engineering (Subphases 6.1, 6.2, 6.3, 6.4)
"""

from .demonstrations import (
    demonstrate_token_and_context_estimation,
    demonstrate_generation_configuration,
    demonstrate_model_registration_and_selection,
    demonstrate_prompting_techniques,
    demonstrate_template_rendering,
    demonstrate_autoops_error_analysis_prompt,
    demonstrate_autoops_test_failure_prompt,
    run_all_demonstrations,
)

from .provider_examples import (
    MockDemonstrationProvider,
    run_error_log_explanation_example,
    run_test_failure_analysis_example,
    run_debugging_suggestions_example,
    run_code_review_example,
    run_all_provider_examples,
)

from .application_examples import (
    example_structured_error_analysis,
    example_structured_test_failure,
    example_harmless_tool_execution,
    example_approval_workflow,
    example_conversation_management,
    example_orchestrated_workflow,
    run_all_application_examples,
)

from .applications_demo import (
    DynamicScriptedProvider,
    run_all_applications_demo,
)

__all__ = [
    # 6.1
    "demonstrate_token_and_context_estimation",
    "demonstrate_generation_configuration",
    "demonstrate_model_registration_and_selection",
    "demonstrate_prompting_techniques",
    "demonstrate_template_rendering",
    "demonstrate_autoops_error_analysis_prompt",
    "demonstrate_autoops_test_failure_prompt",
    "run_all_demonstrations",
    # 6.2
    "MockDemonstrationProvider",
    "run_error_log_explanation_example",
    "run_test_failure_analysis_example",
    "run_debugging_suggestions_example",
    "run_code_review_example",
    "run_all_provider_examples",
    # 6.3
    "example_structured_error_analysis",
    "example_structured_test_failure",
    "example_harmless_tool_execution",
    "example_approval_workflow",
    "example_conversation_management",
    "example_orchestrated_workflow",
    "run_all_application_examples",
    # 6.4
    "DynamicScriptedProvider",
    "run_all_applications_demo",
]
