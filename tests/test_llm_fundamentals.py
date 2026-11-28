"""test_llm_fundamentals.py - Comprehensive Unit & Integration Tests for Phase 6.1.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)

Verifies:
1. Token Estimation & Context Capacity Utilities (prose vs code modes, empty/whitespace, chat overhead, overflows).
2. Generation Configuration (validation of ranges, presets, serialization).
3. Model Registry & Selection (registration, duplicates, lookups, multi-criteria filtering, best-fit selection).
4. Prompting Techniques (zero-shot, few-shot, role-based, step-by-step, constrained).
5. Prompt Templates (variable extraction, validation, safe rendering, MissingVariableError).
6. Structured Prompt Manager (single string compilation, chat messages format).
7. AutoOps-Specific Prompts (all 5 templates, safety constraints, evidence vs assumption separation).
8. Practical Demonstrations (deterministic runner execution).
"""

from typing import Dict, Any, List
import pytest

from llm.fundamentals.concepts import get_concept, list_concepts
from llm.fundamentals.token_utils import (
    estimate_token_count,
    estimate_message_tokens,
    estimate_total_request_tokens,
    validate_context_window,
    calculate_remaining_context,
)
from llm.fundamentals.generation_config import GenerationConfig
from llm.fundamentals.model_registry import ModelMetadata, ModelRegistry
from llm.fundamentals.model_selection import ModelSelector
from llm.prompting.techniques import (
    build_zero_shot_prompt,
    build_few_shot_prompt,
    build_role_prompt,
    build_step_by_step_prompt,
    build_constrained_prompt,
)
from llm.prompting.templates import (
    PromptTemplate,
    MissingVariableError,
    PromptTemplateError,
)
from llm.prompting.prompt_manager import StructuredPrompt, PromptManager
from llm.prompting.autoops_prompts import (
    AUTOOPS_PROMPT_TEMPLATES,
    ERROR_LOG_TEMPLATE,
    TEST_FAILURE_TEMPLATE,
    DEBUGGING_SUGGESTION_TEMPLATE,
    CODE_REVIEW_TEMPLATE,
    PERFORMANCE_INVESTIGATION_TEMPLATE,
)
from llm.examples.demonstrations import run_all_demonstrations


# ============================================================================
# 1. LLM Concepts Tests
# ============================================================================
class TestLLMConcepts:
    """Verifies concept lookup and metadata integrity."""

    def test_get_concept_valid(self):
        concept = get_concept("tokens_and_tokenization")
        assert concept is not None
        assert "Tokens and Tokenization" in concept.title
        assert len(concept.technical_details) > 20

    def test_get_concept_invalid_returns_none(self):
        assert get_concept("non_existent_concept_xyz") is None

    def test_list_concepts(self):
        all_concepts = list_concepts()
        assert len(all_concepts) >= 8
        assert any(c["concept_id"] == "context_window" for c in all_concepts)


# ============================================================================
# 2. Token Estimation & Context Window Tests
# ============================================================================
class TestTokenUtils:
    """Verifies heuristic token estimation and context capacity verification."""

    def test_estimate_token_count_prose(self):
        text = "Database connection pool exhausted: 20 of 20 connections in use at 10.0.1.25:5432"
        tokens = estimate_token_count(text, mode="general")
        assert tokens > 0
        # Approximately 80 chars / 4.0 ~ 20 tokens
        assert 15 <= tokens <= 35

    def test_estimate_token_count_code_higher_density(self):
        code_snippet = "def test_conn():\n    assert conn.is_active() == True\n"
        general_tokens = estimate_token_count(code_snippet, mode="general")
        code_tokens = estimate_token_count(code_snippet, mode="code_or_log")
        assert code_tokens >= general_tokens

    def test_estimate_token_count_empty_and_whitespace(self):
        assert estimate_token_count("") == 0
        assert estimate_token_count("   \n\t  ") == 0

    def test_estimate_token_count_invalid_type_raises(self):
        with pytest.raises(TypeError):
            estimate_token_count(12345)  # type: ignore

    def test_estimate_message_tokens_with_overhead(self):
        messages = [
            {"role": "system", "content": "You are an assistant."},
            {"role": "user", "content": "Explain error."}
        ]
        tokens = estimate_message_tokens(messages)
        # Should include content + role + per-message framing overhead
        assert tokens > 10

    def test_estimate_total_request_tokens(self):
        res = estimate_total_request_tokens("Test prompt", expected_output_tokens=500)
        assert res["prompt_tokens"] > 0
        assert res["expected_output_tokens"] == 500
        assert res["total_estimated_tokens"] == res["prompt_tokens"] + 500

    def test_validate_context_window_valid(self):
        res = validate_context_window(prompt_tokens=2000, expected_output_tokens=1000, context_window=8192)
        assert res["is_valid"] is True
        assert res["remaining_context"] == 8192 - 3000
        assert res["overflow_tokens"] == 0
        assert res["warning"] is None

    def test_validate_context_window_overflow(self):
        res = validate_context_window(prompt_tokens=5000, expected_output_tokens=4000, context_window=8192)
        assert res["is_valid"] is False
        assert res["remaining_context"] == 0
        assert res["overflow_tokens"] == 9000 - 8192
        assert "Context window exceeded" in res["warning"]

    def test_calculate_remaining_context(self):
        assert calculate_remaining_context(3000, 8192) == 5192
        assert calculate_remaining_context(10000, 8192) == 0


# ============================================================================
# 3. Generation Configuration Tests
# ============================================================================
class TestGenerationConfig:
    """Verifies generation parameters validation, presets, and serialization."""

    def test_valid_default_config(self):
        cfg = GenerationConfig()
        assert cfg.temperature == 0.7
        assert cfg.max_output_tokens == 1024
        assert cfg.top_p == 1.0

    def test_deterministic_preset(self):
        det = GenerationConfig.deterministic(max_output_tokens=500)
        assert det.temperature == 0.0
        assert det.max_output_tokens == 500

    def test_creative_preset(self):
        creat = GenerationConfig.creative(max_output_tokens=2000)
        assert creat.temperature == 0.7
        assert creat.max_output_tokens == 2000

    def test_invalid_temperature_raises_error(self):
        with pytest.raises(ValueError, match="temperature must be between"):
            GenerationConfig(temperature=-0.5)
        with pytest.raises(ValueError, match="temperature must be between"):
            GenerationConfig(temperature=2.5)

    def test_invalid_max_tokens_raises_error(self):
        with pytest.raises(ValueError, match="max_output_tokens must be a positive integer"):
            GenerationConfig(max_output_tokens=0)
        with pytest.raises(ValueError, match="max_output_tokens must be a positive integer"):
            GenerationConfig(max_output_tokens=-100)

    def test_serialization_roundtrip(self):
        cfg = GenerationConfig(
            temperature=0.2,
            top_p=0.9,
            top_k=50,
            max_output_tokens=256,
            stop_sequences=["\n\n", "DONE"]
        )
        data = cfg.to_dict()
        assert data["temperature"] == 0.2
        assert data["stop_sequences"] == ["\n\n", "DONE"]

        reconstructed = GenerationConfig.from_dict(data)
        assert reconstructed.temperature == cfg.temperature
        assert reconstructed.stop_sequences == cfg.stop_sequences


# ============================================================================
# 4. Model Registry & Selection Tests
# ============================================================================
class TestModelRegistryAndSelection:
    """Verifies model registration, duplicate handling, and deterministic selection."""

    def test_registry_default_models_loaded(self):
        registry = ModelRegistry(load_defaults=True)
        models = registry.list_models()
        assert len(models) >= 8

        # Verify key industry providers are represented
        providers = {m.provider for m in models}
        assert "OpenAI" in providers
        assert "Anthropic" in providers
        assert "Google" in providers
        assert "Meta" in providers
        assert "Qwen" in providers

    def test_registry_lookup_and_case_insensitivity(self):
        registry = ModelRegistry(load_defaults=True)
        model = registry.get_model("openai/gpt-4o")
        assert model.display_name == "GPT-4o"
        assert model.context_window == 128000

        # Case-insensitive lookup
        model_caps = registry.get_model("OPENAI/GPT-4O")
        assert model_caps.model_id == "openai/gpt-4o"

    def test_registry_missing_model_raises_key_error(self):
        registry = ModelRegistry(load_defaults=False)
        with pytest.raises(KeyError, match="not found in registry"):
            registry.get_model("non_existent_model")

    def test_registry_duplicate_registration_raises_error(self):
        registry = ModelRegistry(load_defaults=False)
        m = ModelMetadata(
            model_id="custom/test-model",
            display_name="Test Model",
            provider="Custom",
            model_family="Test",
            model_type="chat",
            context_window=32000,
            max_output_tokens=4096,
            deployment_type="open_weights"
        )
        registry.register_model(m)
        with pytest.raises(ValueError, match="already registered"):
            registry.register_model(m, overwrite=False)

        # Overwrite=True succeeds
        registry.register_model(m, overwrite=True)
        assert registry.has_model("custom/test-model")

    def test_model_selector_filtering(self):
        registry = ModelRegistry(load_defaults=True)
        selector = ModelSelector(registry)

        # Filter by open weights
        open_weights = selector.filter_models(deployment_type="open_weights")
        assert len(open_weights) >= 3
        assert all(m.deployment_type == "open_weights" for m in open_weights)

        # Filter by min context window
        long_ctx = selector.filter_models(min_context_window=1000000)
        assert len(long_ctx) >= 2
        assert all(m.context_window >= 1000000 for m in long_ctx)

    def test_model_selector_select_best_fit(self):
        registry = ModelRegistry(load_defaults=True)
        selector = ModelSelector(registry)

        best_fit = selector.select_best_fit(
            prompt_tokens=5000,
            expected_output_tokens=1000,
            required_capabilities=["code"],
            preferred_deployment="open_weights"
        )
        assert best_fit is not None
        assert best_fit.deployment_type == "open_weights"
        assert best_fit.context_window >= 6000


# ============================================================================
# 5. Prompting Techniques Tests
# ============================================================================
class TestPromptingTechniques:
    """Verifies prompt construction patterns."""

    def test_build_zero_shot_prompt(self):
        p = build_zero_shot_prompt("Classify log category", "Database deadlock on table orders")
        assert "Classify log category" in p
        assert "Database deadlock on table orders" in p

    def test_build_few_shot_prompt(self):
        examples = [
            {"input": "Pool exhausted", "output": "Database"},
            {"input": "Packet drop", "output": "Network"}
        ]
        p = build_few_shot_prompt("Triage logs", examples, "Disk space zero")
        assert "Example 1:" in p
        assert "Pool exhausted" in p
        assert "Example 2:" in p
        assert "Disk space zero" in p

    def test_build_role_prompt(self):
        p = build_role_prompt(
            role="Senior Performance Architect",
            task="Analyze latency spike",
            context="CPU utilization at 98% for 15 minutes."
        )
        assert "You are a Senior Performance Architect." in p
        assert "CPU utilization at 98%" in p

    def test_build_step_by_step_prompt(self):
        steps = ["Identify exception", "Check log timestamp", "Recommend fix"]
        p = build_step_by_step_prompt("Triage incident", steps, "NullPointer in Auth.py:12")
        assert "1. Identify exception" in p
        assert "2. Check log timestamp" in p
        assert "3. Recommend fix" in p

    def test_build_constrained_prompt(self):
        p = build_constrained_prompt(
            instruction="Summarize error",
            input_data="Error code 500",
            constraints=["Do not invent causes", "Limit to 2 sentences"],
            output_format="JSON"
        )
        assert "Strict Constraints:" in p
        assert "- Do not invent causes" in p
        assert "Output Format:\nJSON" in p


# ============================================================================
# 6. Prompt Templates Tests
# ============================================================================
class TestPromptTemplates:
    """Verifies variable validation, substitution, and safe rendering."""

    def test_template_variable_extraction(self):
        t = PromptTemplate(
            template_str="Hello {name}, your role is {role} in {env} with literal {{escaped_brace}}."
        )
        assert t.variables == {"name", "role", "env"}
        assert t.required_variables == {"name", "role", "env"}

    def test_template_rendering_success(self):
        t = PromptTemplate(
            template_str="Service: {service}, Env: {env}",
            default_variables={"env": "staging"}
        )
        out = t.render(service="auth-service")
        assert out == "Service: auth-service, Env: staging"

        # Overriding default variable
        out_override = t.render(service="auth-service", env="production")
        assert out_override == "Service: auth-service, Env: production"

    def test_template_missing_variable_raises_error(self):
        t = PromptTemplate(template_str="File: {file_path}, Line: {line_num}")
        with pytest.raises(MissingVariableError) as exc_info:
            t.render(file_path="main.py")
        assert "line_num" in str(exc_info.value)

    def test_template_validate_inputs(self):
        t = PromptTemplate(
            template_str="{a} + {b} + {c}",
            default_variables={"c": "default_c"}
        )
        res = t.validate_inputs(a="val_a", extra_param="val_extra")
        assert res["is_valid"] is False
        assert "b" in res["missing_variables"]
        assert "extra_param" in res["extra_variables"]


# ============================================================================
# 7. Structured Prompt Manager Tests
# ============================================================================
class TestPromptManager:
    """Verifies StructuredPrompt single-string and chat message rendering."""

    def test_structured_prompt_to_single_string(self):
        prompt = StructuredPrompt(
            system_instruction="You are an AutoOps Assistant.",
            user_instruction="Analyze this log message.",
            context="Database pool connection timeout at 10.0.1.25",
            constraints=["Do not invent root causes."]
        )
        text = prompt.to_single_string()
        assert "### SYSTEM INSTRUCTION" in text
        assert "### CONSTRAINTS" in text
        assert "### CONTEXT & TELEMETRY" in text
        assert "### TASK DIRECTIVE" in text

    def test_structured_prompt_to_chat_messages(self):
        prompt = StructuredPrompt(
            system_instruction="You are an AutoOps Assistant.",
            user_instruction="Analyze this log message.",
            context="Database pool timeout.",
            constraints=["Never propose destructive commands."]
        )
        messages = prompt.to_chat_messages()
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert "Never propose destructive commands." in messages[0]["content"]
        assert messages[1]["role"] == "user"
        assert "Database pool timeout." in messages[1]["content"]

    def test_prompt_manager_registration_and_render(self):
        mgr = PromptManager()
        tpl = PromptTemplate("Service {svc} status: {status}")
        mgr.register_template("service_status", tpl)

        assert "service_status" in mgr.list_templates()
        out = mgr.render_template("service_status", svc="payment", status="HEALTHY")
        assert out == "Service payment status: HEALTHY"


# ============================================================================
# 8. AutoOps-Specific Prompts Tests
# ============================================================================
class TestAutoOpsPrompts:
    """Verifies the 5 production-grade AutoOps prompt templates."""

    def test_all_five_templates_registered(self):
        assert len(AUTOOPS_PROMPT_TEMPLATES) == 5
        assert "error_log_explanation" in AUTOOPS_PROMPT_TEMPLATES
        assert "test_failure_analysis" in AUTOOPS_PROMPT_TEMPLATES
        assert "debugging_suggestions" in AUTOOPS_PROMPT_TEMPLATES
        assert "source_code_review" in AUTOOPS_PROMPT_TEMPLATES
        assert "performance_investigation" in AUTOOPS_PROMPT_TEMPLATES

    def test_error_log_template_rendering(self):
        rendered = ERROR_LOG_TEMPLATE.render(
            service_name="payment-gateway",
            log_message="Database connection pool exhausted at 10.0.1.25:5432 after 4120ms"
        )
        assert "payment-gateway" in rendered
        assert "Database connection pool exhausted" in rendered
        assert "Do NOT invent a root cause" in rendered
        assert "Never propose destructive commands" in rendered

    def test_test_failure_template_rendering(self):
        rendered = TEST_FAILURE_TEMPLATE.render(
            test_name="test_checkout_flow",
            test_file="tests/test_checkout.py",
            failure_message="AssertionError: Expected 200 OK but got 500 Internal Error"
        )
        assert "test_checkout_flow" in rendered
        assert "500 Internal Error" in rendered
        assert "Identify the exact failing assertion" in rendered

    def test_debugging_suggestions_template_rendering(self):
        rendered = DEBUGGING_SUGGESTION_TEMPLATE.render(
            incident_summary="Intermittent checkout gateway 504 timeouts",
            observed_symptoms="Requests hang for 15s then fail with gateway timeout",
            affected_components="api-gateway, order-service"
        )
        assert "api-gateway, order-service" in rendered
        assert "Formulate 3 distinct diagnostic hypotheses" in rendered
        assert "Do not declare a root cause as fact" in rendered

    def test_code_review_template_rendering(self):
        rendered = CODE_REVIEW_TEMPLATE.render(
            file_path="src/service.py",
            change_description="Refactored database connection pooling",
            code_diff="+ conn = pool.acquire()\n- conn = pool.get_connection()"
        )
        assert "src/service.py" in rendered
        assert "Audit the diff for logical bugs" in rendered
        assert "Check for resource leaks" in rendered

    def test_performance_investigation_template_rendering(self):
        rendered = PERFORMANCE_INVESTIGATION_TEMPLATE.render(
            service_name="analytics-worker",
            metric_name="p99_latency_ms",
            threshold_exceeded="p99 exceeded 2500ms (SLA: 500ms)",
            duration_of_spike="22 minutes"
        )
        assert "analytics-worker" in rendered
        assert "p99 exceeded 2500ms" in rendered
        assert "Categorize the probable bottleneck" in rendered


# ============================================================================
# 9. Practical Demonstrations Tests
# ============================================================================
class TestDemonstrations:
    """Verifies that the practical demonstration runner executes cleanly."""

    def test_run_all_demonstrations(self):
        results = run_all_demonstrations()
        assert "token_and_context_estimation" in results
        assert "generation_configuration" in results
        assert "model_registration_and_selection" in results
        assert "prompting_techniques" in results
        assert "template_rendering" in results
        assert "autoops_error_analysis_prompt" in results
        assert "autoops_test_failure_prompt" in results

        assert results["model_registration_and_selection"]["total_registered_models"] >= 8
        assert "payment-gateway" in results["autoops_error_analysis_prompt"]
        assert "test_concurrent_payment_lock" in results["autoops_test_failure_prompt"]
