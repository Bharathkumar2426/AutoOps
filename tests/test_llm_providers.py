"""test_llm_providers.py - Comprehensive Unit & Integration Tests for LLM Providers.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.2)

Tests:
1. Data structures: ChatMessage, UsageInfo, LLMRequest, LLMResponse, FinishReason.
2. Configuration & Credentials: ProviderConfig, environment variables, mask_secret, secret leak prevention.
3. Hosted provider adapters:
   - OpenAIProvider (missing SDK, missing key, mocked success, error mapping).
   - AnthropicProvider (missing SDK, missing key, system extraction, mocked success, error mapping).
   - GeminiProvider (missing SDK, missing key, mocked success, error mapping).
4. Local Ollama adapter:
   - OllamaProvider (URL formatting, parameter mapping, mocked success, connection error, model 404, timeout).
5. ProviderManager & Model Routing:
   - Registration, lookup, default provider.
   - Direct routing.
   - Safe fallback execution:
     * Only when explicitly configured.
     * Transient errors retry / fallback.
     * Non-transient errors (AuthenticationError) immediately fail without fallback.
     * Fallback audit trail in metadata.
6. AutoOps integration examples:
   - Error log explanation, test failure analysis, debugging suggestions, code review.

All tests are 100% offline, deterministic, and require zero external accounts or credentials.
"""

import os
import unittest
from unittest.mock import MagicMock, patch

from llm.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ChatMessage,
    UsageInfo,
    FinishReason,
    ProviderError,
    AuthenticationError,
    RateLimitError,
    TimeoutError,
    ModelNotFoundError,
    ProviderUnavailableError,
    SDKNotInstalledError,
    InvalidRequestError,
)
from llm.providers.config import ProviderConfig, mask_secret
from llm.providers.openai_provider import OpenAIProvider
from llm.providers.anthropic_provider import AnthropicProvider
from llm.providers.gemini_provider import GeminiProvider
from llm.providers.ollama_provider import OllamaProvider
from llm.providers.manager import ProviderManager, FallbackError, create_default_provider_manager
from llm.fundamentals.generation_config import GenerationConfig
from llm.examples.provider_examples import (
    MockDemonstrationProvider,
    run_error_log_explanation_example,
    run_test_failure_analysis_example,
    run_debugging_suggestions_example,
    run_code_review_example,
)


# ==============================================================================
# 1. Test Provider Data Structures
# ==============================================================================

class TestProviderDataStructures(unittest.TestCase):
    """Tests for normalized request and response data structures."""

    def test_chat_message(self):
        msg = ChatMessage(role="user", content="Explain OOM crash")
        self.assertEqual(msg.role, "user")
        self.assertEqual(msg.content, "Explain OOM crash")
        d = msg.to_dict()
        self.assertEqual(d, {"role": "user", "content": "Explain OOM crash"})

        reconstructed = ChatMessage.from_dict({"role": "system", "content": "Be concise"})
        self.assertEqual(reconstructed.role, "system")

    def test_usage_info_never_fabricates(self):
        # Empty usage info preserves None
        u_empty = UsageInfo()
        self.assertIsNone(u_empty.input_tokens)
        self.assertIsNone(u_empty.output_tokens)
        self.assertIsNone(u_empty.total_tokens)

        # Reported tokens are faithfully stored
        u_filled = UsageInfo(input_tokens=100, output_tokens=50, total_tokens=150)
        self.assertEqual(u_filled.input_tokens, 100)
        self.assertEqual(u_filled.output_tokens, 50)
        self.assertEqual(u_filled.total_tokens, 150)
        self.assertEqual(u_filled.to_dict()["total_tokens"], 150)

    def test_llm_request_prompt_and_messages(self):
        req_prompt = LLMRequest(prompt="Single prompt test")
        messages = req_prompt.get_messages()
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].role, "user")
        self.assertEqual(messages[0].content, "Single prompt test")
        self.assertEqual(req_prompt.get_prompt_text(), "Single prompt test")

        req_chat = LLMRequest(messages=[
            {"role": "system", "content": "System rule"},
            {"role": "user", "content": "User question"}
        ])
        chat_msgs = req_chat.get_messages()
        self.assertEqual(len(chat_msgs), 2)
        self.assertEqual(chat_msgs[0].role, "system")
        self.assertIn("SYSTEM RULE", req_chat.get_prompt_text().upper())

    def test_llm_response_serialization(self):
        resp = LLMResponse(
            text="Response text",
            provider="test-prov",
            model="test-model",
            usage=UsageInfo(input_tokens=10, output_tokens=20, total_tokens=30),
            finish_reason=FinishReason.STOP.value,
            latency_seconds=0.123
        )
        d = resp.to_dict()
        self.assertEqual(d["text"], "Response text")
        self.assertEqual(d["provider"], "test-prov")
        self.assertEqual(d["usage"]["total_tokens"], 30)
        self.assertEqual(d["finish_reason"], "stop")


# ==============================================================================
# 2. Test Configuration & Credential Safety
# ==============================================================================

class TestProviderConfig(unittest.TestCase):
    """Tests for ProviderConfig validation and credential secrecy."""

    def test_mask_secret(self):
        self.assertEqual(mask_secret(None), "<not set>")
        self.assertEqual(mask_secret(""), "<not set>")
        self.assertEqual(mask_secret("1234"), "****")
        masked = mask_secret("sk-proj-1234567890abcdef", visible_chars=4)
        self.assertTrue(masked.startswith("sk-p"))
        self.assertTrue(masked.endswith("cdef"))
        self.assertIn("...", masked)
        self.assertNotIn("1234567890", masked)

    def test_provider_config_validation(self):
        with self.assertRaises(ValueError):
            ProviderConfig(provider="", model="gpt-4o")

        with self.assertRaises(ValueError):
            ProviderConfig(provider="openai", model="")

        with self.assertRaises(ValueError):
            ProviderConfig(provider="openai", model="gpt-4o", timeout=-5.0)

        with self.assertRaises(ValueError):
            ProviderConfig(provider="openai", model="gpt-4o", max_retries=-1)

    def test_credential_resolution_and_secrecy(self):
        # 1. Explicit key
        cfg = ProviderConfig(provider="openai", model="gpt-4o", api_key="sk-secret-12345678")
        self.assertEqual(cfg.get_api_key(), "sk-secret-12345678")
        self.assertTrue(cfg.has_credentials())

        # Secret MUST NOT appear in __repr__ or __str__
        repr_str = repr(cfg)
        self.assertNotIn("sk-secret-12345678", repr_str)
        self.assertIn("...", repr_str)

        # to_dict hides secret by default
        d_masked = cfg.to_dict()
        self.assertNotIn("sk-secret-12345678", d_masked["api_key"])
        d_plain = cfg.to_dict(include_secrets=True)
        self.assertEqual(d_plain["api_key"], "sk-secret-12345678")

    def test_environment_variable_fallback(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-env-key-abcdef9999"}):
            cfg = ProviderConfig(provider="openai", model="gpt-4o")
            self.assertEqual(cfg.get_api_key(), "sk-env-key-abcdef9999")
            self.assertTrue(cfg.has_credentials())

        with patch.dict(os.environ, {}, clear=True):
            cfg = ProviderConfig(provider="openai", model="gpt-4o")
            self.assertIsNone(cfg.get_api_key())
            self.assertFalse(cfg.has_credentials())


# ==============================================================================
# 3. Test OpenAI Provider
# ==============================================================================

class TestOpenAIProvider(unittest.TestCase):
    """Tests for OpenAI provider adapter with mocking and error normalization."""

    def test_missing_sdk_raises_sdk_not_installed_error(self):
        prov = OpenAIProvider(ProviderConfig(provider="openai", model="gpt-4o", api_key="sk-test"))
        with patch.dict("sys.modules", {"openai": None}):
            with self.assertRaises(SDKNotInstalledError) as cm:
                prov.generate(LLMRequest(prompt="Hello"))
            self.assertEqual(cm.exception.package_name, "openai")
            self.assertIn("pip install openai", cm.exception.install_cmd)

    def test_missing_api_key_raises_authentication_error(self):
        prov = OpenAIProvider(ProviderConfig(provider="openai", model="gpt-4o", api_key=None))
        # Ensure openai module appears present to bypass SDKNotInstalled check
        with patch.dict("sys.modules", {"openai": MagicMock()}):
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(AuthenticationError):
                    prov.generate(LLMRequest(prompt="Hello"))

    def test_mocked_successful_openai_generation(self):
        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "OpenAI generated analysis"
        mock_choice.finish_reason = "stop"

        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 50
        mock_usage.completion_tokens = 25
        mock_usage.total_tokens = 75

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = mock_usage
        mock_response.system_fingerprint = "fp_abc123"

        mock_client.chat.completions.create.return_value = mock_response

        prov = OpenAIProvider(
            config=ProviderConfig(provider="openai", model="gpt-4o-mini"),
            client=mock_client
        )
        self.assertTrue(prov.check_availability())

        gen_cfg = GenerationConfig.deterministic(max_output_tokens=256)
        resp = prov.generate(LLMRequest(prompt="Analyze log", config=gen_cfg))

        self.assertEqual(resp.text, "OpenAI generated analysis")
        self.assertEqual(resp.provider, "openai")
        self.assertEqual(resp.model, "gpt-4o-mini")
        self.assertEqual(resp.finish_reason, "stop")
        self.assertIsNotNone(resp.usage)
        self.assertEqual(resp.usage.input_tokens, 50)
        self.assertEqual(resp.usage.output_tokens, 25)
        self.assertEqual(resp.usage.total_tokens, 75)

        # Verify client arguments
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gpt-4o-mini")
        self.assertEqual(call_kwargs["temperature"], 0.0)
        self.assertEqual(call_kwargs["max_tokens"], 256)

    def test_openai_error_normalization(self):
        mock_client = MagicMock()
        prov = OpenAIProvider(client=mock_client)

        # 1. Rate Limit Error
        class MockRateLimitError(Exception):
            pass
        mock_client.chat.completions.create.side_effect = MockRateLimitError("Rate limit reached: 429 quota")
        with self.assertRaises(RateLimitError):
            prov.generate(LLMRequest(prompt="test"))

        # 2. Timeout Error
        class MockTimeout(Exception):
            pass
        mock_client.chat.completions.create.side_effect = MockTimeout("Request timed out after 30s")
        with self.assertRaises(TimeoutError):
            prov.generate(LLMRequest(prompt="test"))

        # 3. Model Not Found Error
        class MockNotFoundError(Exception):
            pass
        mock_client.chat.completions.create.side_effect = MockNotFoundError("The model `gpt-unknown` does not exist")
        with self.assertRaises(ModelNotFoundError):
            prov.generate(LLMRequest(prompt="test", model="gpt-unknown"))


# ==============================================================================
# 4. Test Anthropic Provider
# ==============================================================================

class TestAnthropicProvider(unittest.TestCase):
    """Tests for Anthropic Claude provider adapter."""

    def test_missing_sdk_raises_sdk_not_installed_error(self):
        prov = AnthropicProvider(ProviderConfig(provider="anthropic", model="claude-3-5-sonnet", api_key="sk-ant"))
        with patch.dict("sys.modules", {"anthropic": None}):
            with self.assertRaises(SDKNotInstalledError) as cm:
                prov.generate(LLMRequest(prompt="Hello"))
            self.assertEqual(cm.exception.package_name, "anthropic")
            self.assertIn("pip install anthropic", cm.exception.install_cmd)

    def test_system_prompt_extraction_and_message_formatting(self):
        prov = AnthropicProvider()
        msgs = [
            ChatMessage(role="system", content="System instruction 1"),
            ChatMessage(role="system", content="System instruction 2"),
            ChatMessage(role="user", content="User prompt"),
        ]
        sys_str, formatted = prov._format_messages_for_anthropic(msgs)
        self.assertIn("System instruction 1", sys_str)
        self.assertIn("System instruction 2", sys_str)
        self.assertEqual(len(formatted), 1)
        self.assertEqual(formatted[0], {"role": "user", "content": "User prompt"})

    def test_mocked_successful_anthropic_generation(self):
        mock_client = MagicMock()
        mock_block = MagicMock()
        mock_block.text = "Anthropic Claude analysis"

        mock_usage = MagicMock()
        mock_usage.input_tokens = 60
        mock_usage.output_tokens = 40

        mock_resp = MagicMock()
        mock_resp.content = [mock_block]
        mock_resp.usage = mock_usage
        mock_resp.stop_reason = "end_turn"
        mock_resp.id = "msg_12345"

        mock_client.messages.create.return_value = mock_resp

        prov = AnthropicProvider(
            config=ProviderConfig(provider="anthropic", model="claude-3-5-sonnet-20241022"),
            client=mock_client
        )

        resp = prov.generate(LLMRequest(
            prompt="Analyze stack trace",
            config=GenerationConfig.balanced(max_output_tokens=500)
        ))

        self.assertEqual(resp.text, "Anthropic Claude analysis")
        self.assertEqual(resp.provider, "anthropic")
        self.assertEqual(resp.finish_reason, "stop")
        self.assertEqual(resp.usage.input_tokens, 60)
        self.assertEqual(resp.usage.output_tokens, 40)
        self.assertEqual(resp.usage.total_tokens, 100)

        call_args = mock_client.messages.create.call_args.kwargs
        self.assertEqual(call_args["model"], "claude-3-5-sonnet-20241022")
        self.assertEqual(call_args["max_tokens"], 500)
        self.assertEqual(call_args["temperature"], 0.3)

    def test_anthropic_error_normalization(self):
        mock_client = MagicMock()
        prov = AnthropicProvider(client=mock_client)

        class MockAnthropicAuthError(Exception):
            pass
        mock_client.messages.create.side_effect = MockAnthropicAuthError("401 invalid api key")
        with self.assertRaises(AuthenticationError):
            prov.generate(LLMRequest(prompt="test"))


# ==============================================================================
# 5. Test Gemini Provider
# ==============================================================================

class TestGeminiProvider(unittest.TestCase):
    """Tests for Google Gemini provider adapter."""

    def test_missing_sdk_raises_sdk_not_installed_error(self):
        prov = GeminiProvider(ProviderConfig(provider="gemini", model="gemini-2.5-flash", api_key="gemini-key"))
        with patch.dict("sys.modules", {"google.genai": None, "google.generativeai": None, "google": None}):
            with self.assertRaises(SDKNotInstalledError) as cm:
                prov.generate(LLMRequest(prompt="Hello"))
            self.assertEqual(cm.exception.package_name, "google-genai")

    def test_default_model_selected_when_unspecified(self):
        """Verifies gemini-2.5-flash is the default model when no model is explicitly supplied."""
        self.assertEqual(GeminiProvider.DEFAULT_MODEL, "gemini-2.5-flash")

        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "Generated with default model"
        mock_client.generate_content.return_value = mock_resp

        # 1. No ProviderConfig passed at all
        prov = GeminiProvider(client=mock_client)
        self.assertEqual(prov.config.model, "gemini-2.5-flash")

        req = LLMRequest(prompt="Explain stack trace")
        self.assertIsNone(req.model)

        resp = prov.generate(req)
        self.assertEqual(resp.model, "gemini-2.5-flash")
        self.assertEqual(resp.text, "Generated with default model")

        # Verify underlying call used the new default model
        call_kwargs = mock_client.generate_content.call_args[1]
        self.assertEqual(call_kwargs["model"], "gemini-2.5-flash")

    def test_explicit_model_precedence(self):
        """Verifies that explicitly supplied model takes precedence at all levels."""
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "Generated with explicit model"
        mock_client.generate_content.return_value = mock_resp

        # Case 1: Provider has default model, request specifies explicit model
        prov_default = GeminiProvider(client=mock_client)
        resp1 = prov_default.generate(LLMRequest(prompt="Code review", model="gemini-1.5-pro"))
        self.assertEqual(resp1.model, "gemini-1.5-pro")
        self.assertEqual(mock_client.generate_content.call_args[1]["model"], "gemini-1.5-pro")

        # Case 2: Provider configured with explicit model, request has no model
        prov_explicit = GeminiProvider(
            config=ProviderConfig(provider="gemini", model="gemini-custom-enterprise"),
            client=mock_client
        )
        resp2 = prov_explicit.generate(LLMRequest(prompt="Code review"))
        self.assertEqual(resp2.model, "gemini-custom-enterprise")
        self.assertEqual(mock_client.generate_content.call_args[1]["model"], "gemini-custom-enterprise")

        # Case 3: Request model overrides provider-configured model
        resp3 = prov_explicit.generate(LLMRequest(prompt="Code review", model="gemini-request-override"))
        self.assertEqual(resp3.model, "gemini-request-override")
        self.assertEqual(mock_client.generate_content.call_args[1]["model"], "gemini-request-override")

    def test_mocked_successful_gemini_generation(self):
        """Verifies response parsing with usage metadata and finish reason."""
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "Gemini generated review"

        mock_candidate = MagicMock()
        mock_candidate.finish_reason = "STOP"
        mock_resp.candidates = [mock_candidate]

        mock_usage = MagicMock()
        mock_usage.prompt_token_count = 80
        mock_usage.candidates_token_count = 35
        mock_usage.total_token_count = 115
        mock_resp.usage_metadata = mock_usage

        mock_client.generate_content.return_value = mock_resp

        prov = GeminiProvider(
            config=ProviderConfig(provider="gemini", model="gemini-2.5-flash"),
            client=mock_client
        )

        resp = prov.generate(LLMRequest(prompt="Review code"))
        self.assertEqual(resp.text, "Gemini generated review")
        self.assertEqual(resp.provider, "gemini")
        self.assertEqual(resp.model, "gemini-2.5-flash")
        self.assertEqual(resp.finish_reason, "stop")
        self.assertEqual(resp.usage.input_tokens, 80)
        self.assertEqual(resp.usage.output_tokens, 35)
        self.assertEqual(resp.usage.total_tokens, 115)

    def test_google_genai_sdk_client_generation(self):
        """Verifies compatibility with google.genai Client style (client.models.generate_content)."""
        # Create client mock with .models.generate_content
        mock_client = MagicMock(spec=["models"])
        mock_resp = MagicMock()
        mock_resp.text = "google-genai client response"
        mock_client.models.generate_content.return_value = mock_resp

        prov = GeminiProvider(client=mock_client)
        resp = prov.generate(LLMRequest(prompt="Test prompt"))

        self.assertEqual(resp.text, "google-genai client response")
        self.assertEqual(resp.model, "gemini-2.5-flash")
        mock_client.models.generate_content.assert_called_once()
        call_kwargs = mock_client.models.generate_content.call_args[1]
        self.assertEqual(call_kwargs["model"], "gemini-2.5-flash")

    def test_gemini_response_parsing_variants(self):
        """Verifies parsing across candidate structures, finish reasons, and missing usage."""
        mock_client = MagicMock()

        # Subcase A: text in candidate parts rather than top-level .text
        mock_part = MagicMock()
        mock_part.text = "Candidate part text"
        mock_cand = MagicMock()
        mock_cand.finish_reason = "MAX_TOKENS"
        mock_cand.content.parts = [mock_part]

        mock_resp = MagicMock(spec=["candidates", "usage_metadata"])
        mock_resp.candidates = [mock_cand]
        mock_resp.usage_metadata = None
        mock_client.generate_content.return_value = mock_resp

        prov = GeminiProvider(client=mock_client)
        resp = prov.generate(LLMRequest(prompt="Test"))
        self.assertEqual(resp.text, "Candidate part text")
        self.assertEqual(resp.finish_reason, "length")
        self.assertIsNone(resp.usage)

        # Subcase B: safety finish reason
        mock_cand.finish_reason = "SAFETY"
        resp_safety = prov.generate(LLMRequest(prompt="Test"))
        self.assertEqual(resp_safety.finish_reason, "content_filter")

    def test_gemini_error_handling_and_normalization(self):
        """Verifies that all Google Gemini exceptions are mapped to normalized ProviderErrors."""
        class PermissionDenied(Exception):
            pass
        class ResourceExhausted(Exception):
            pass
        class DeadlineExceeded(Exception):
            pass
        class NotFound(Exception):
            pass
        class Unavailable(Exception):
            pass
        class InvalidArgument(Exception):
            pass

        mock_client = MagicMock()
        prov = GeminiProvider(client=mock_client)

        error_matrix = [
            (PermissionDenied("Permission denied on project"), AuthenticationError),
            (Exception("401 Unauthorized API key not valid"), AuthenticationError),
            (ResourceExhausted("Rate limit exceeded"), RateLimitError),
            (Exception("429 Resource quota exhausted"), RateLimitError),
            (DeadlineExceeded("Deadline exceeded"), TimeoutError),
            (Exception("Request timed out waiting for response"), TimeoutError),
            (NotFound("Resource not found"), ModelNotFoundError),
            (Exception("404 Model gemini-2.5-flash is not found"), ModelNotFoundError),
            (Unavailable("Service unavailable"), ProviderUnavailableError),
            (ConnectionError("Connection to host failed"), ProviderUnavailableError),
            (InvalidArgument("Invalid argument provided"), InvalidRequestError),
            (ValueError("Unexpected format"), ProviderError),
        ]

        for exc, expected_type in error_matrix:
            mock_client.generate_content.side_effect = exc
            with self.assertRaises(expected_type):
                prov.generate(LLMRequest(prompt="Hello"))

        # Empty prompt error
        mock_client.generate_content.side_effect = None
        with self.assertRaises(InvalidRequestError):
            prov.generate(LLMRequest(prompt=""))

    def test_missing_api_key_raises_authentication_error(self):
        """Verifies AuthenticationError when client is not injected and API key is absent."""
        prov = GeminiProvider(config=ProviderConfig(provider="gemini", model="gemini-2.5-flash", api_key=None))
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=True):
            with self.assertRaises(AuthenticationError):
                prov._get_client()

    def test_gemini_client_api_version_configuration(self):
        """Verifies Gemini client defaults to v1beta and respects custom API version configuration."""
        # 1. Default API version is v1beta
        self.assertEqual(GeminiProvider.DEFAULT_API_VERSION, "v1beta")
        prov_default = GeminiProvider()
        self.assertEqual(prov_default.api_version, "v1beta")

        # 2. Custom API version via extra_settings
        prov_custom = GeminiProvider(
            config=ProviderConfig(
                provider="gemini",
                model="gemini-2.5-flash",
                extra_settings={"api_version": "v1"}
            )
        )
        self.assertEqual(prov_custom.api_version, "v1")

        # 3. Direct constructor api_version parameter
        prov_direct = GeminiProvider(api_version="v1beta")
        self.assertEqual(prov_direct.api_version, "v1beta")

        # 4. Verify genai.Client initialization receives http_options with api_version
        with patch("google.genai.Client") as mock_client_cls:
            prov = GeminiProvider(
                config=ProviderConfig(provider="gemini", model="gemini-2.5-flash", api_key="test-api-key")
            )
            client = prov._get_client()
            mock_client_cls.assert_called_once_with(
                api_key="test-api-key",
                http_options={"api_version": "v1beta"}
            )

    def test_gemini_preserves_system_instruction_and_structured_json_config(self):
        """Verifies that system instructions, response_mime_type, and response_schema are passed to client config."""
        mock_client = MagicMock(spec=["models"])
        mock_resp = MagicMock()
        mock_resp.text = '{"status": "ok"}'
        mock_client.models.generate_content.return_value = mock_resp

        prov = GeminiProvider(client=mock_client)

        from pydantic import BaseModel
        class SamplePlan(BaseModel):
            status: str

        req = LLMRequest(
            prompt="User prompt",
            messages=[
                ChatMessage(role="system", content="System instruction prompt"),
                ChatMessage(role="user", content="User prompt"),
            ],
            config=GenerationConfig(
                response_mime_type="application/json",
                response_schema=SamplePlan,
            ),
            metadata={
                "system_instruction": "System instruction prompt",
                "response_mime_type": "application/json",
                "response_schema": SamplePlan,
            }
        )

        resp = prov.generate(req)
        self.assertEqual(resp.text, '{"status": "ok"}')

        mock_client.models.generate_content.assert_called_once()
        call_kwargs = mock_client.models.generate_content.call_args[1]
        cfg = call_kwargs["config"]
        self.assertEqual(cfg["system_instruction"], "System instruction prompt")
        self.assertEqual(cfg["response_mime_type"], "application/json")
        self.assertEqual(cfg["response_schema"], SamplePlan)


# ==============================================================================
# 6. Test Ollama Local Provider
# ==============================================================================

class TestOllamaProvider(unittest.TestCase):
    """Tests for local Ollama REST API adapter."""

    def test_mocked_successful_ollama_chat(self):
        mock_http = MagicMock()
        mock_http.return_value = {
            "model": "llama3.1:8b",
            "message": {"role": "assistant", "content": "Local Ollama Llama3 analysis"},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 95,
            "eval_count": 48,
            "total_duration": 1500000000
        }

        prov = OllamaProvider(
            config=ProviderConfig(provider="ollama", model="llama3.1:8b", base_url="http://localhost:11434"),
            http_client=mock_http
        )
        self.assertTrue(prov.check_availability())
        self.assertTrue(prov.ping())

        resp = prov.generate(LLMRequest(
            prompt="Analyze logs",
            config=GenerationConfig.deterministic(max_output_tokens=256)
        ))

        self.assertEqual(resp.text, "Local Ollama Llama3 analysis")
        self.assertEqual(resp.provider, "ollama")
        self.assertEqual(resp.model, "llama3.1:8b")
        self.assertEqual(resp.finish_reason, "stop")
        self.assertEqual(resp.usage.input_tokens, 95)
        self.assertEqual(resp.usage.output_tokens, 48)
        self.assertEqual(resp.usage.total_tokens, 143)

        # Verify endpoint and options payload
        endpoint, payload, timeout = mock_http.call_args[0]
        self.assertEqual(endpoint, "/api/chat")
        self.assertEqual(payload["model"], "llama3.1:8b")
        self.assertEqual(payload["options"]["temperature"], 0.0)
        self.assertEqual(payload["options"]["num_predict"], 256)

    def test_ollama_model_not_found_handling(self):
        import urllib.error
        mock_http = MagicMock()
        http_err = urllib.error.HTTPError(
            url="http://localhost:11434/api/chat",
            code=404,
            msg="Not Found",
            hdrs={},
            fp=None
        )
        mock_http.side_effect = http_err

        # Test standard urllib error mapping in _send_request
        prov = OllamaProvider(
            config=ProviderConfig(provider="ollama", model="nonexistent:model")
        )
        with patch("urllib.request.urlopen", side_effect=http_err):
            with self.assertRaises(ModelNotFoundError) as cm:
                prov.generate(LLMRequest(prompt="Hello"))
            self.assertIn("ollama pull nonexistent:model", str(cm.exception))

    def test_ollama_connection_refused_handling(self):
        import urllib.error
        url_err = urllib.error.URLError("Connection refused [Errno 111]")
        prov = OllamaProvider(
            config=ProviderConfig(provider="ollama", model="llama3.1:8b")
        )
        with patch("urllib.request.urlopen", side_effect=url_err):
            with self.assertRaises(ProviderUnavailableError) as cm:
                prov.generate(LLMRequest(prompt="Hello"))
            self.assertIn("ollama serve", str(cm.exception))

    def test_ollama_timeout_handling(self):
        import urllib.error
        url_err = urllib.error.URLError("timed out")
        prov = OllamaProvider(
            config=ProviderConfig(provider="ollama", model="llama3.1:8b", timeout=5.0)
        )
        with patch("urllib.request.urlopen", side_effect=url_err):
            with self.assertRaises(TimeoutError) as cm:
                prov.generate(LLMRequest(prompt="Hello"))
            self.assertIn("timed out", str(cm.exception))


# ==============================================================================
# 7. Test ProviderManager & Model Routing
# ==============================================================================

class TestProviderManager(unittest.TestCase):
    """Tests for ProviderManager registry, routing, and fallback chains."""

    def setUp(self):
        self.mgr = ProviderManager()
        self.mock_p1 = MagicMock(spec=BaseLLMProvider)
        self.mock_p1.provider_name = "provider_1"
        self.mock_p1.name = "provider_1"
        self.mock_p1.check_availability.return_value = True

        self.mock_p2 = MagicMock(spec=BaseLLMProvider)
        self.mock_p2.provider_name = "provider_2"
        self.mock_p2.name = "provider_2"
        self.mock_p2.check_availability.return_value = True

        self.mgr.register_provider("p1", self.mock_p1, is_default=True)
        self.mgr.register_provider("p2", self.mock_p2, is_default=False)

    def test_registration_and_lookup(self):
        self.assertEqual(self.mgr.default_provider, "p1")
        self.assertEqual(self.mgr.get_provider("p1"), self.mock_p1)
        self.assertEqual(self.mgr.get_provider(), self.mock_p1)
        self.assertEqual(self.mgr.get_provider("p2"), self.mock_p2)

        with self.assertRaises(ProviderError):
            self.mgr.get_provider("unknown_prov")

    def test_direct_generation_routing(self):
        expected_resp = LLMResponse(text="Success", provider="p1", model="m1")
        self.mock_p1.generate.return_value = expected_resp

        req = LLMRequest(prompt="Hello")
        resp = self.mgr.generate(req, provider_name="p1")
        self.assertEqual(resp.text, "Success")
        self.mock_p1.generate.assert_called_once_with(req)
        self.mock_p2.generate.assert_not_called()

    def test_non_transient_auth_error_never_falls_back(self):
        """AuthenticationError is non-transient and must abort immediately without trying fallback."""
        self.mock_p1.generate.side_effect = AuthenticationError("Invalid API Key", provider="p1")
        self.mock_p2.generate.return_value = LLMResponse(text="Fallback response", provider="p2", model="m2")

        req = LLMRequest(prompt="Hello")
        with self.assertRaises(AuthenticationError):
            self.mgr.generate(req, provider_name="p1", fallback_providers=["p2"])

        self.mock_p1.generate.assert_called_once()
        self.mock_p2.generate.assert_not_called()

    def test_transient_error_engages_explicit_fallback(self):
        """TimeoutError on primary provider triggers explicit fallback provider."""
        self.mock_p1.generate.side_effect = TimeoutError("Primary timed out", provider="p1")
        fallback_resp = LLMResponse(text="Fallback success", provider="p2", model="m2")
        self.mock_p2.generate.return_value = fallback_resp

        req = LLMRequest(prompt="Analyze log")
        resp = self.mgr.generate(req, provider_name="p1", fallback_providers=["p2"], max_retries=0)

        self.assertEqual(resp.text, "Fallback success")
        self.assertIn("fallback_trail", resp.metadata)
        self.assertEqual(len(resp.metadata["fallback_trail"]), 1)
        self.assertEqual(resp.metadata["fallback_trail"][0]["provider"], "p1")

    def test_all_providers_failing_raises_fallback_error(self):
        self.mock_p1.generate.side_effect = TimeoutError("P1 timeout", provider="p1")
        self.mock_p2.generate.side_effect = ProviderUnavailableError("P2 down", provider="p2")

        req = LLMRequest(prompt="Analyze log")
        with self.assertRaises(FallbackError) as cm:
            self.mgr.generate(req, provider_name="p1", fallback_providers=["p2"], max_retries=0)

        self.assertEqual(len(cm.exception.errors), 2)

    def test_create_default_provider_manager(self):
        default_mgr = create_default_provider_manager()
        providers = default_mgr.list_providers()
        self.assertIn("openai", providers)
        self.assertIn("anthropic", providers)
        self.assertIn("gemini", providers)
        self.assertIn("ollama", providers)
        self.assertEqual(default_mgr.default_provider, "ollama")


# ==============================================================================
# 8. Test AutoOps Integration Examples
# ==============================================================================

class TestAutoOpsIntegrationExamples(unittest.TestCase):
    """Tests executing the 4 AutoOps integration scenarios using simulated provider."""

    def setUp(self):
        self.mock_prov = MockDemonstrationProvider()

    def test_error_log_explanation_integration(self):
        resp = run_error_log_explanation_example(provider=self.mock_prov, use_mock=False)
        self.assertIsInstance(resp, LLMResponse)
        self.assertIn("Root Cause Summary", resp.text)
        self.assertIn("PostgreSQL", resp.text)
        self.assertIsNotNone(resp.usage)

    def test_test_failure_analysis_integration(self):
        resp = run_test_failure_analysis_example(provider=self.mock_prov, use_mock=False)
        self.assertIsInstance(resp, LLMResponse)
        self.assertIn("Failure Mechanism", resp.text)
        self.assertIn("test_calculate_summary_statistics", resp.text)

    def test_debugging_suggestions_integration(self):
        resp = run_debugging_suggestions_example(provider=self.mock_prov, use_mock=False)
        self.assertIsInstance(resp, LLMResponse)
        self.assertIn("Working Hypothesis", resp.text)
        self.assertIn("cache", resp.text.lower())

    def test_code_review_integration(self):
        resp = run_code_review_example(provider=self.mock_prov, use_mock=False)
        self.assertIsInstance(resp, LLMResponse)
        self.assertIn("SQL Injection", resp.text)
        self.assertIn("transaction", resp.text.lower())


if __name__ == "__main__":
    unittest.main()
