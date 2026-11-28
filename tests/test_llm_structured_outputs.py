"""test_llm_structured_outputs.py - Comprehensive Unit & Integration Tests for Phase 6.3.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.3)

Tests:
1. Structured Outputs & Schemas:
   - Valid JSON extraction (plain and markdown fenced).
   - Invalid JSON handling (JSONParseError).
   - Missing fields and type mismatch detection (SchemaValidationError).
   - Safe handling of extra fields.
   - AutoOps schemas: ErrorAnalysisOutput, TestFailureAnalysisOutput,
     DebuggingRecommendationsOutput, CodeReviewOutput, PerformanceAnalysisOutput.
   - Bounded retry correction loop.
2. Function Calling & Tool Architecture:
   - Tool registration and duplicate prevention.
   - Tool discovery.
   - Argument validation (types, enums, required/optional, defaults, unexpected keys).
   - Unknown tools rejection.
   - Tool execution and error trapping.
   - OpenAI/Anthropic format serialization.
3. Security & Human Approval:
   - Block unapproved sensitive actions.
   - Grant explicit approval and verify execution.
   - Explicit denial permanently blocks execution.
   - Reject invalid approval requests.
   - Prohibit unregistered tool execution.
4. Conversation & Application Orchestration:
   - Message roles and validation.
   - Token-budget-aware history pruning.
   - End-to-end orchestrated workflows uniting templates, providers, schemas, and tools.

All tests are 100% deterministic, offline, and require zero external services or API keys.
"""

import unittest
from unittest.mock import MagicMock
import json

from llm.structured.validators import parse_json_markdown, JSONParseError, SchemaValidationError
from llm.structured.schemas import (
    ErrorAnalysisOutput,
    TestFailureAnalysisOutput,
    DebuggingRecommendationsOutput,
    CodeReviewOutput,
    CodeReviewFinding,
    PerformanceAnalysisOutput,
)
from llm.structured.output_parser import StructuredOutputParser
from llm.tools.tool_schemas import (
    ToolParameter,
    ToolDefinition,
    ToolCallRequest,
    ToolCallResult,
    ToolExecutionStatus,
)
from llm.tools.tool_registry import (
    ToolRegistry,
    ToolRegistrationError,
    ToolAlreadyRegisteredError,
    ToolNotFoundError,
    ToolArgumentError,
)
from llm.tools.approval import (
    ApprovalManager,
    ApprovalStatus,
    ApprovalRecord,
    ApprovalRequiredError,
    ApprovalDeniedError,
)
from llm.tools.tool_executor import ToolExecutor
from llm.conversation.history import ConversationMessage, MessageRole
from llm.conversation.manager import ConversationManager, HistoryStrategy
from llm.application.orchestrator import LLMApplicationOrchestrator, OrchestrationResult
from llm.providers.base import BaseLLMProvider, LLMRequest, LLMResponse, UsageInfo
from llm.providers.config import ProviderConfig
from llm.providers.manager import ProviderManager
from llm.prompting.templates import PromptTemplate


# ==============================================================================
# 1. Test Structured Outputs & Schema Validation
# ==============================================================================

class TestStructuredOutputs(unittest.TestCase):
    """Tests for JSON extraction, schema enforcement, and output parsing."""

    def test_parse_json_markdown_variations(self):
        # 1. Direct JSON
        obj = parse_json_markdown('{"status": "ok", "count": 42}')
        self.assertEqual(obj, {"status": "ok", "count": 42})

        # 2. Markdown fenced block
        md_text = "Here is the result:\n```json\n{\"answer\": true}\n```\nHope that helps!"
        self.assertEqual(parse_json_markdown(md_text), {"answer": True})

        # 3. Code fence without json specifier
        fenced_plain = "```\n[1, 2, 3]\n```"
        self.assertEqual(parse_json_markdown(fenced_plain), [1, 2, 3])

        # 4. Embedded JSON object in prose
        prose_text = "Analysis completed. The payload is {\"code\": 200} recorded."
        self.assertEqual(parse_json_markdown(prose_text), {"code": 200})

    def test_parse_json_markdown_invalid_cases(self):
        with self.assertRaises(JSONParseError):
            parse_json_markdown("")

        with self.assertRaises(JSONParseError):
            parse_json_markdown("Plain text without any curly braces or brackets.")

        with self.assertRaises(JSONParseError):
            parse_json_markdown("```json\n{unquoted_key: 123}\n```")

    def test_error_analysis_schema_validation(self):
        valid_data = {
            "error_summary": "DB pool exhausted",
            "observed_evidence": ["20 of 20 connections active", "timeout 5000ms"],
            "possible_explanations": ["Leak in session close", "Sudden traffic surge"],
            "confidence": "HIGH",
            "suggested_investigation_steps": ["Check active connection queries in pg_stat_activity"]
        }
        parser = StructuredOutputParser(ErrorAnalysisOutput)
        res = parser.parse(json.dumps(valid_data))
        self.assertIsInstance(res, ErrorAnalysisOutput)
        self.assertEqual(res.error_summary, "DB pool exhausted")
        self.assertEqual(res.confidence, "HIGH")

    def test_schema_validation_missing_required_fields(self):
        # Missing observed_evidence and suggested_investigation_steps
        invalid_data = {
            "error_summary": "DB pool exhausted",
            "possible_explanations": ["Leak in session close"]
        }
        parser = StructuredOutputParser(ErrorAnalysisOutput)
        with self.assertRaises(SchemaValidationError) as cm:
            parser.parse(json.dumps(invalid_data))
        self.assertIn("observed_evidence", str(cm.exception))

    def test_schema_validation_extra_fields_ignored_safely(self):
        data_with_extra = {
            "error_summary": "Disk full",
            "observed_evidence": ["df -h reports 100% on /var/log"],
            "possible_explanations": ["Unrotated debug logs"],
            "confidence": "MEDIUM",
            "suggested_investigation_steps": ["Inspect du -sh /var/log/*"],
            "extra_hallucinated_field": "ignore me cleanly"
        }
        parser = StructuredOutputParser(ErrorAnalysisOutput)
        res = parser.parse(json.dumps(data_with_extra))
        self.assertEqual(res.error_summary, "Disk full")
        self.assertFalse(hasattr(res, "extra_hallucinated_field"))

    def test_test_failure_analysis_schema(self):
        tf_data = {
            "test_name": "test_auth_token_refresh",
            "failure_summary": "AssertionError: 401 != 200",
            "error_details": "Response status was 401 instead of 200",
            "possible_causes": ["Refresh token expired prematurely"],
            "suggested_debugging_steps": ["Check system clock sync in mock harness"]
        }
        parser = StructuredOutputParser(TestFailureAnalysisOutput)
        obj = parser.parse(json.dumps(tf_data))
        self.assertEqual(obj.test_name, "test_auth_token_refresh")

    def test_debugging_recommendations_schema(self):
        dbg_data = {
            "problem_description": "Intermittent deadlocks in order checkout",
            "recommended_action": "Order database locking sequence by account_id asc",
            "reason": "Prevents reciprocal lock cycles across concurrent checkouts",
            "risk_level": "LOW",
            "verification_steps": ["Run concurrency test with 50 threads"]
        }
        parser = StructuredOutputParser(DebuggingRecommendationsOutput)
        obj = parser.parse(json.dumps(dbg_data))
        self.assertEqual(obj.risk_level, "LOW")

    def test_code_review_schema(self):
        cr_data = {
            "overall_summary": "PR contains critical security flaw.",
            "findings": [
                {
                    "severity": "CRITICAL",
                    "file_or_location": "services/auth.py:55",
                    "explanation": "Password stored in plaintext logger",
                    "suggested_improvement": "Redact credentials before logging"
                }
            ]
        }
        parser = StructuredOutputParser(CodeReviewOutput)
        obj = parser.parse(json.dumps(cr_data))
        self.assertEqual(len(obj.findings), 1)
        self.assertEqual(obj.findings[0].severity, "CRITICAL")

    def test_performance_analysis_schema(self):
        perf_data = {
            "observed_performance_issue": "High p99 latency during report generation",
            "available_evidence": ["CPU at 100% on worker node", "Flame graph shows regex compilation"],
            "possible_bottleneck": "Uncompiled regex in tight loop",
            "suggested_measurement": "Profile with py-spy",
            "recommended_investigation": ["Pre-compile regex pattern using re.compile()"]
        }
        parser = StructuredOutputParser(PerformanceAnalysisOutput)
        obj = parser.parse(json.dumps(perf_data))
        self.assertEqual(obj.possible_bottleneck, "Uncompiled regex in tight loop")

    def test_bounded_retry_loop_recovers_from_schema_error(self):
        parser = StructuredOutputParser(ErrorAnalysisOutput)
        mock_prov = MagicMock(spec=BaseLLMProvider)

        # Attempt 1 returns broken JSON, Attempt 2 returns valid schema JSON
        resp1 = LLMResponse(text="Broken {not valid json}", provider="mock", model="m")
        valid_json = json.dumps({
            "error_summary": "Recovered error summary",
            "observed_evidence": ["Evidence 1"],
            "possible_explanations": ["Hypothesis 1"],
            "confidence": "LOW",
            "suggested_investigation_steps": ["Action 1"]
        })
        resp2 = LLMResponse(text=valid_json, provider="mock", model="m")
        mock_prov.generate.side_effect = [resp1, resp2]

        req = LLMRequest(prompt="Analyze issue")
        res = parser.parse_with_retry(mock_prov, req, max_retries=2)
        self.assertEqual(res.error_summary, "Recovered error summary")
        self.assertEqual(mock_prov.generate.call_count, 2)


# ==============================================================================
# 2. Test Function Calling & Tool Architecture
# ==============================================================================

class TestToolArchitecture(unittest.TestCase):
    """Tests for ToolRegistry, parameter validation, and execution."""

    def setUp(self):
        self.registry = ToolRegistry()

    def test_tool_registration_and_duplicate_rejection(self):
        def sample_fn(x: int) -> int:
            return x * 2

        self.registry.register(
            name="multiply",
            func=sample_fn,
            description="Multiplies by two",
            parameters={"x": ToolParameter(name="x", type="integer", description="Input integer")}
        )

        self.assertTrue(self.registry.has_tool("multiply"))
        self.assertIn("multiply", self.registry.list_tools())

        # Duplicate registration must fail
        with self.assertRaises(ToolAlreadyRegisteredError):
            self.registry.register(name="multiply", func=sample_fn, description="duplicate")

        # Invalid registration
        with self.assertRaises(ToolRegistrationError):
            self.registry.register(name="", func=sample_fn, description="empty name")

        with self.assertRaises(ToolRegistrationError):
            self.registry.register(name="bad_func", func="not_a_func", description="bad")

    def test_argument_validation_success_and_defaults(self):
        self.registry.register(
            name="fetch_logs",
            func=lambda svc, limit=10: f"{svc}:{limit}",
            description="Fetches logs",
            parameters={
                "svc": ToolParameter(name="svc", type="string", description="Service name", required=True),
                "limit": ToolParameter(name="limit", type="integer", description="Limit", required=False, default=10)
            }
        )

        # Explicit args
        v1 = self.registry.validate_arguments("fetch_logs", {"svc": "api", "limit": 25})
        self.assertEqual(v1, {"svc": "api", "limit": 25})

        # Missing optional arg -> default populated
        v2 = self.registry.validate_arguments("fetch_logs", {"svc": "api"})
        self.assertEqual(v2, {"svc": "api", "limit": 10})

    def test_argument_validation_type_and_enum_checks(self):
        self.registry.register(
            name="set_level",
            func=lambda level, active: True,
            description="Set level",
            parameters={
                "level": ToolParameter(name="level", type="string", description="Log level", enum_values=["INFO", "DEBUG"]),
                "active": ToolParameter(name="active", type="boolean", description="Active flag")
            }
        )

        # Type mismatch for boolean
        with self.assertRaises(ToolArgumentError) as cm:
            self.registry.validate_arguments("set_level", {"level": "INFO", "active": "not_bool"})
        self.assertIn("expected boolean", str(cm.exception))

        # Enum value mismatch
        with self.assertRaises(ToolArgumentError) as cm:
            self.registry.validate_arguments("set_level", {"level": "INVALID", "active": True})
        self.assertIn("not in permitted choices", str(cm.exception))

    def test_unexpected_arguments_rejected(self):
        self.registry.register(
            name="ping",
            func=lambda host: f"pong {host}",
            description="Ping host",
            parameters={"host": ToolParameter(name="host", type="string", description="Hostname")},
            allow_extra_args=False
        )

        with self.assertRaises(ToolArgumentError) as cm:
            self.registry.validate_arguments("ping", {"host": "localhost", "malicious_extra": 123})
        self.assertIn("Unexpected arguments", str(cm.exception))

    def test_tool_format_conversions(self):
        self.registry.register(
            name="get_metrics",
            func=lambda metric: 100,
            description="Fetches metric value",
            parameters={"metric": ToolParameter(name="metric", type="string", description="Name")}
        )
        openai_fmt = self.registry.to_openai_tools()
        self.assertEqual(openai_fmt[0]["type"], "function")
        self.assertEqual(openai_fmt[0]["function"]["name"], "get_metrics")

        anthropic_fmt = self.registry.to_anthropic_tools()
        self.assertEqual(anthropic_fmt[0]["name"], "get_metrics")
        self.assertIn("input_schema", anthropic_fmt[0])


# ==============================================================================
# 3. Test Security, Approval & Tool Execution
# ==============================================================================

class TestToolExecutionAndApproval(unittest.TestCase):
    """Tests for safe tool execution, human-in-the-loop approvals, and denial."""

    def setUp(self):
        self.registry = ToolRegistry()
        self.approval_mgr = ApprovalManager()
        self.executor = ToolExecutor(self.registry, self.approval_mgr)

    def test_harmless_tool_executes_without_approval(self):
        self.registry.register(
            name="add",
            func=lambda a, b: a + b,
            description="Adds two numbers",
            parameters={
                "a": ToolParameter(name="a", type="integer", description="a"),
                "b": ToolParameter(name="b", type="integer", description="b")
            },
            requires_approval=False
        )

        call = ToolCallRequest(call_id="c1", tool_name="add", arguments={"a": 10, "b": 20})
        res = self.executor.execute(call)
        self.assertEqual(res.status, ToolExecutionStatus.SUCCESS)
        self.assertEqual(res.result, 30)

    def test_approval_required_tool_cannot_execute_without_approval(self):
        self.registry.register(
            name="drop_cache",
            func=lambda: "Cache cleared",
            description="Drops system cache",
            requires_approval=True
        )

        call = ToolCallRequest(call_id="c_drop", tool_name="drop_cache", arguments={})
        res = self.executor.execute(call)

        # Must return APPROVAL_REQUIRED and create a pending record
        self.assertEqual(res.status, ToolExecutionStatus.APPROVAL_REQUIRED)
        self.assertIn("approval_request_id", res.result)
        req_id = res.result["approval_request_id"]

        record = self.approval_mgr.get_record(req_id)
        self.assertEqual(record.status, ApprovalStatus.PENDING)

    def test_explicit_approval_enables_execution(self):
        self.registry.register(
            name="purge_queue",
            func=lambda queue_name: f"Purged {queue_name}",
            description="Purges dead letter queue",
            parameters={"queue_name": ToolParameter(name="queue_name", type="string", description="Queue name")},
            requires_approval=True
        )

        call = ToolCallRequest(call_id="c_purge", tool_name="purge_queue", arguments={"queue_name": "dlq"})
        # 1. Unapproved call
        res_initial = self.executor.execute(call)
        req_id = res_initial.result["approval_request_id"]

        # 2. Grant approval
        self.approval_mgr.approve(req_id, reason="Authorized by incident manager")
        self.assertTrue(self.approval_mgr.is_approved(req_id))

        # 3. Re-execute with approval ID
        res_final = self.executor.execute(call, approval_id=req_id)
        self.assertEqual(res_final.status, ToolExecutionStatus.SUCCESS)
        self.assertEqual(res_final.result, "Purged dlq")
        self.assertTrue(res_final.approval_recorded)

    def test_explicit_denial_blocks_execution(self):
        self.registry.register(
            name="truncate_table",
            func=lambda: "Truncated",
            description="Truncates database table",
            requires_approval=True
        )

        call = ToolCallRequest(call_id="c_trunc", tool_name="truncate_table", arguments={})
        res_initial = self.executor.execute(call)
        req_id = res_initial.result["approval_request_id"]

        # Deny the request
        self.approval_mgr.deny(req_id, reason="Destructive operations forbidden")

        # Attempt execution with denied ID
        res_denied = self.executor.execute(call, approval_id=req_id)
        self.assertEqual(res_denied.status, ToolExecutionStatus.DENIED)
        self.assertIn("Destructive operations forbidden", res_denied.error)

    def test_unknown_tool_rejection(self):
        call = ToolCallRequest(call_id="c_unknown", tool_name="unregistered_tool", arguments={})
        res = self.executor.execute(call)
        self.assertEqual(res.status, ToolExecutionStatus.ERROR)
        self.assertIn("not registered", res.error)

    def test_tool_internal_exception_handling(self):
        def failing_tool():
            raise ZeroDivisionError("division by zero in metric calculation")

        self.registry.register(name="fail_calc", func=failing_tool, description="Always fails")
        res = self.executor.execute(ToolCallRequest(call_id="c_fail", tool_name="fail_calc", arguments={}))
        self.assertEqual(res.status, ToolExecutionStatus.ERROR)
        self.assertIn("ZeroDivisionError", res.error)


# ==============================================================================
# 4. Test Conversation Management & Context Truncation
# ==============================================================================

class TestConversationManagement(unittest.TestCase):
    """Tests for conversation tracking and token-budget context pruning."""

    def test_conversation_message_validation(self):
        msg = ConversationMessage(role="user", content="Hello")
        self.assertEqual(msg.role, "user")
        self.assertEqual(msg.content, "Hello")

        # Empty content without tool_calls raises error
        with self.assertRaises(ValueError):
            ConversationMessage(role="user", content="")

    def test_token_budget_pruning_preserves_system_prompt(self):
        # Budget of 80 tokens will require pruning older dialogue
        conv = ConversationManager(max_context_tokens=80, strategy=HistoryStrategy.TOKEN_BUDGET)
        conv.add_system_message("SYSTEM: Strict incident response guidelines.")
        conv.add_user_message("Turn 1: Database connection is timing out at 10.0.1.5 with error code 5432.")
        conv.add_assistant_message("Turn 1 Reply: Checking connection pool exhaustion and firewall rules.")
        conv.add_user_message("Turn 2: What is the current pool occupancy?")

        context_msgs = conv.get_context_messages()
        # System message MUST be preserved
        self.assertEqual(context_msgs[0].role, "system")
        self.assertIn("Strict incident response guidelines", context_msgs[0].content)
        # Most recent turn MUST be preserved
        self.assertEqual(context_msgs[-1].content, "Turn 2: What is the current pool occupancy?")

    def test_sliding_window_strategy(self):
        conv = ConversationManager(max_messages=2, strategy=HistoryStrategy.SLIDING_WINDOW)
        conv.add_system_message("System prompt")
        conv.add_user_message("Msg 1")
        conv.add_assistant_message("Msg 2")
        conv.add_user_message("Msg 3")

        msgs = conv.get_context_messages()
        # System + last 2 dialogue messages = 3 total messages
        self.assertEqual(len(msgs), 3)
        self.assertEqual(msgs[0].role, "system")
        self.assertEqual(msgs[1].content, "Msg 2")
        self.assertEqual(msgs[2].content, "Msg 3")


# ==============================================================================
# 5. Test Application Orchestrator
# ==============================================================================

class TestApplicationOrchestrator(unittest.TestCase):
    """Tests for LLMApplicationOrchestrator workflow integration."""

    def test_orchestrator_structured_task(self):
        valid_json = json.dumps({
            "error_summary": "Network timeout to redis cache",
            "observed_evidence": ["SocketTimeoutException after 2000ms"],
            "possible_explanations": ["High load on redis shard 1"],
            "confidence": "HIGH",
            "suggested_investigation_steps": ["Check redis INFO stats"]
        })

        mock_prov = MagicMock(spec=BaseLLMProvider)
        mock_prov.generate.return_value = LLMResponse(text=valid_json, provider="mock", model="m1")

        pm = ProviderManager()
        pm.register_provider("mock", mock_prov, is_default=True)

        orchestrator = LLMApplicationOrchestrator(provider_manager=pm)
        res = orchestrator.run_task(
            user_input="Analyze this redis timeout",
            schema=ErrorAnalysisOutput
        )

        self.assertIsInstance(res, OrchestrationResult)
        self.assertIsInstance(res.structured_data, ErrorAnalysisOutput)
        self.assertEqual(res.structured_data.error_summary, "Network timeout to redis cache")

    def test_orchestrator_tool_call_workflow(self):
        registry = ToolRegistry()
        registry.register(
            name="query_db_status",
            func=lambda: {"status": "ONLINE", "connections": 5},
            description="Checks database status"
        )

        simulated_response = json.dumps({
            "tool_call": {
                "id": "tc_123",
                "name": "query_db_status",
                "arguments": {}
            }
        })

        mock_prov = MagicMock(spec=BaseLLMProvider)
        mock_prov.generate.return_value = LLMResponse(text=simulated_response, provider="mock", model="m1")

        pm = ProviderManager()
        pm.register_provider("mock", mock_prov, is_default=True)

        orchestrator = LLMApplicationOrchestrator(provider_manager=pm, tool_registry=registry)
        res = orchestrator.run_task(user_input="Check db status")

        self.assertEqual(len(res.tool_calls), 1)
        self.assertEqual(res.tool_calls[0].tool_name, "query_db_status")
        self.assertEqual(len(res.tool_results), 1)
        self.assertEqual(res.tool_results[0].status, ToolExecutionStatus.SUCCESS)
        self.assertEqual(res.tool_results[0].result, {"status": "ONLINE", "connections": 5})


if __name__ == "__main__":
    unittest.main()
