"""demonstrations.py - Deterministic Demonstrations for LLM Fundamentals & Prompt Engineering.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)

Provides 7 practical, deterministic demonstrations:
1. Token and Context Estimation.
2. Generation Configuration and Presets.
3. Model Registration, Filtering, and Best-Fit Selection.
4. Zero-Shot and Few-Shot Prompting Techniques.
5. Parameterized Prompt-Template Rendering.
6. AutoOps Error-Analysis Prompt Generation.
7. AutoOps Test-Failure Prompt Generation.

IMPORTANT NOTICE:
These examples construct, format, and validate engineering prompts. They do NOT execute
live LLM inference, API calls, or model downloads.
"""

from typing import Dict, Any, List
import sys
from pathlib import Path

# Ensure repository root in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llm.fundamentals.token_utils import (
    estimate_token_count,
    estimate_message_tokens,
    validate_context_window,
)
from llm.fundamentals.generation_config import GenerationConfig
from llm.fundamentals.model_registry import ModelRegistry, ModelMetadata
from llm.fundamentals.model_selection import ModelSelector
from llm.prompting.techniques import (
    build_zero_shot_prompt,
    build_few_shot_prompt,
    build_role_prompt,
)
from llm.prompting.templates import PromptTemplate
from llm.prompting.autoops_prompts import (
    ERROR_LOG_TEMPLATE,
    TEST_FAILURE_TEMPLATE,
)


def demonstrate_token_and_context_estimation() -> Dict[str, Any]:
    """Demonstrates token count estimation and context capacity verification."""
    prose_sample = "Database connection pool exhausted: 20 of 20 connections in use at 10.0.1.25:5432"
    code_sample = "def test_db_pool(): assert pool.active_connections == 20"

    prose_tokens = estimate_token_count(prose_sample, mode="general")
    code_tokens = estimate_token_count(code_sample, mode="code_or_log")

    chat_messages = [
        {"role": "system", "content": "You are a Site Reliability Engineer."},
        {"role": "user", "content": prose_sample}
    ]
    chat_tokens = estimate_message_tokens(chat_messages)

    validation_ok = validate_context_window(
        prompt_tokens=prose_tokens,
        expected_output_tokens=1000,
        context_window=128000
    )

    validation_overflow = validate_context_window(
        prompt_tokens=3000,
        expected_output_tokens=2000,
        context_window=4096
    )

    return {
        "prose_tokens_estimated": prose_tokens,
        "code_tokens_estimated": code_tokens,
        "chat_messages_tokens_estimated": chat_tokens,
        "validation_ok": validation_ok["is_valid"],
        "validation_overflow": validation_overflow["is_valid"],
        "overflow_warning": validation_overflow["warning"]
    }


def demonstrate_generation_configuration() -> Dict[str, Any]:
    """Demonstrates generation parameter configuration and task presets."""
    det_config = GenerationConfig.deterministic(max_output_tokens=512)
    bal_config = GenerationConfig.balanced(max_output_tokens=1024)
    creat_config = GenerationConfig.creative(max_output_tokens=2048)

    return {
        "deterministic": det_config.to_dict(),
        "balanced": bal_config.to_dict(),
        "creative": creat_config.to_dict(),
    }


def demonstrate_model_registration_and_selection() -> Dict[str, Any]:
    """Demonstrates model registry lookup, filtering, and best-fit selection."""
    registry = ModelRegistry(load_defaults=True)
    selector = ModelSelector(registry)

    # Filter open-weight models capable of code
    open_weight_code = selector.filter_models(
        deployment_type="open_weights",
        required_capabilities=["code"]
    )

    # Filter models with at least 1M tokens context
    million_token_models = selector.filter_models(min_context_window=1000000)

    # Select best-fit model for a 10k token prompt
    best_fit = selector.select_best_fit(
        prompt_tokens=10000,
        expected_output_tokens=2000,
        required_capabilities=["code"]
    )

    return {
        "total_registered_models": len(registry.list_models()),
        "open_weight_code_models": [m.display_name for m in open_weight_code],
        "million_token_models": [m.display_name for m in million_token_models],
        "best_fit_model": best_fit.display_name if best_fit else None
    }


def demonstrate_prompting_techniques() -> Dict[str, str]:
    """Demonstrates zero-shot and few-shot prompt construction."""
    zero_shot = build_zero_shot_prompt(
        instruction="Identify the root exception from the following error message:",
        input_text="NullPointerException at PaymentProcessor.java:42"
    )

    few_shot = build_few_shot_prompt(
        instruction="Classify operational log category into Database, Network, Security, or Resource:",
        examples=[
            {"input": "Connection pool timeout after 5000ms", "output": "Database"},
            {"input": "TCP handshake reset by peer 10.0.1.5", "output": "Network"},
            {"input": "Invalid token signature for user 902", "output": "Security"}
        ],
        query="Out of memory: process killed by OOM killer"
    )

    return {
        "zero_shot_prompt": zero_shot,
        "few_shot_prompt": few_shot
    }


def demonstrate_template_rendering() -> Dict[str, Any]:
    """Demonstrates variable validation and safe template rendering."""
    template = PromptTemplate(
        template_str="Analyze incident in {service} environment {env}: {error}",
        default_variables={"env": "staging"}
    )

    # Render with defaults
    rendered_default = template.render(service="auth-service", error="HTTP 500")

    # Render overriding default
    rendered_override = template.render(service="billing-api", env="production", error="Deadlock detected")

    validation = template.validate_inputs(service="worker-svc")

    return {
        "rendered_default": rendered_default,
        "rendered_override": rendered_override,
        "validation_missing": validation["missing_variables"]
    }


def demonstrate_autoops_error_analysis_prompt() -> str:
    """Renders the AutoOps application error log explanation prompt."""
    return ERROR_LOG_TEMPLATE.render(
        service_name="payment-gateway",
        environment="production",
        severity="CRITICAL",
        log_message="Database connection pool exhausted: 20 of 20 connections in use at 10.0.1.25:5432 after 4120ms",
        stack_trace="org.postgresql.util.PSQLException: FATAL: remaining connection slots reserved"
    )


def demonstrate_autoops_test_failure_prompt() -> str:
    """Renders the AutoOps test failure analysis prompt."""
    return TEST_FAILURE_TEMPLATE.render(
        test_name="test_concurrent_payment_lock",
        test_file="tests/test_payment_concurrency.py",
        failure_message="AssertionError: Expected status 'ACQUIRED' but got 'TIMEOUT'",
        assertion_details="assert lock.status == 'ACQUIRED' where lock.status is 'TIMEOUT'",
        recent_code_diff="- timeout_seconds = 5.0\n+ timeout_seconds = 0.5"
    )


def run_all_demonstrations() -> Dict[str, Any]:
    """Executes all 7 demonstrations and returns combined structured results."""
    return {
        "token_and_context_estimation": demonstrate_token_and_context_estimation(),
        "generation_configuration": demonstrate_generation_configuration(),
        "model_registration_and_selection": demonstrate_model_registration_and_selection(),
        "prompting_techniques": demonstrate_prompting_techniques(),
        "template_rendering": demonstrate_template_rendering(),
        "autoops_error_analysis_prompt": demonstrate_autoops_error_analysis_prompt(),
        "autoops_test_failure_prompt": demonstrate_autoops_test_failure_prompt(),
    }


if __name__ == "__main__":
    results = run_all_demonstrations()
    print("AutoOps LLM Fundamentals & Prompt Engineering Demonstrations:")
    print(f"  Token Estimation: {results['token_and_context_estimation']}")
    print(f"  Models Registered: {results['model_registration_and_selection']['total_registered_models']}")
    print(f"  Best Fit Model: {results['model_registration_and_selection']['best_fit_model']}")
    print("\n--- Error Analysis Prompt Preview ---")
    print(results["autoops_error_analysis_prompt"][:350] + "...\n")
