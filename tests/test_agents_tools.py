"""test_agents_tools.py - Unit & Integration Tests for Agent Tools & Function Calling.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.2)

Tests:
1. Tool Registration and Discovery.
2. Duplicate and invalid tool handling.
3. Parameter schema and argument validation.
4. Controlled tool execution (success, error trapping, timing).
5. Safety boundaries (code injection, forbidden shell strings).
6. Execution quota bounding (loop prevention).
7. Builtin engineering tools (pytest failure, evidence search, summary, metadata).
8. Gemini provider function calling integration (formatting & parsing).
9. Deterministic mock provider function calling simulation.
10. ToolAwarePlanningAgent multi-turn execution loop.
11. Infinite loop bounding and unresolved issues tracking.
12. Backward compatibility with Phase 8.1 models and agents.
"""

import unittest
from unittest.mock import MagicMock, patch
import json
import pytest

from llm.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ChatMessage,
    ToolCall,
    FinishReason,
    AuthenticationError,
)
from llm.providers.config import ProviderConfig
from llm.providers.manager import ProviderManager
from llm.providers.gemini_provider import GeminiProvider

from agents.core.identity import AgentConfig, AgentRole
from agents.core.lifecycle import AgentState
from agents.core.task import AgentTask, AgentResponse
from agents.planning.models import EngineeringPlan, ExecutionStep
from agents.mock_provider import DeterministicAgentMockProvider
from agents.factory import create_planning_agent, create_tool_planning_agent

from agents.tools.base import (
    AgentTool,
    ToolParameter,
    ToolRegistrationError,
    ToolAlreadyRegisteredError,
    ToolNotFoundError,
    ToolArgumentError,
    ToolExecutionError,
)
from agents.tools.registry import AgentToolRegistry
from agents.tools.execution import (
    ControlledToolExecutor,
    ToolExecutionStatus,
    ToolExecutionResult,
)
from agents.tools.builtin import (
    analyze_pytest_failure,
    search_evidence,
    summarize_test_failures,
    inspect_project_metadata,
    create_default_engineering_tools,
)
from agents.tools.agent import ToolAwarePlanningAgent


# ==============================================================================
# 1. Tool Registry & Discovery Tests
# ==============================================================================

class TestToolRegistry(unittest.TestCase):
    """Tests for AgentTool and AgentToolRegistry."""

    def test_tool_registration_and_lookup(self):
        registry = AgentToolRegistry()
        tool = AgentTool(
            name="dummy_tool",
            description="A test tool",
            func=lambda x: x * 2,
            parameters={
                "x": ToolParameter(name="x", type="integer", description="Value to multiply")
            },
            category="math",
        )
        registry.register(tool)

        self.assertTrue(registry.has("dummy_tool"))
        self.assertIn("dummy_tool", registry.list_tools())
        self.assertEqual(len(registry), 1)
        self.assertEqual(registry.get("dummy_tool").category, "math")

        declarations = registry.to_function_declarations()
        self.assertEqual(len(declarations), 1)
        self.assertEqual(declarations[0]["name"], "dummy_tool")
        self.assertEqual(declarations[0]["parameters"]["type"], "OBJECT")
        self.assertIn("x", declarations[0]["parameters"]["properties"])

    def test_duplicate_registration_rejected(self):
        registry = AgentToolRegistry()
        tool1 = AgentTool(name="dup_tool", description="Tool 1", func=lambda: 1)
        tool2 = AgentTool(name="dup_tool", description="Tool 2", func=lambda: 2)

        registry.register(tool1)
        with self.assertRaises(ToolAlreadyRegisteredError):
            registry.register(tool2)

    def test_invalid_tool_names_and_callables(self):
        # Empty name
        with self.assertRaises(ToolRegistrationError):
            AgentTool(name="", description="Desc", func=lambda: None)

        # Invalid identifier characters (spaces, special chars)
        with self.assertRaises(ToolRegistrationError):
            AgentTool(name="invalid tool name", description="Desc", func=lambda: None)

        # Non-callable func
        with self.assertRaises(ToolRegistrationError):
            AgentTool(name="bad_func", description="Desc", func="not_a_callable")  # type: ignore

    def test_unregistered_tool_lookup_raises_not_found(self):
        registry = AgentToolRegistry()
        with self.assertRaises(ToolNotFoundError):
            registry.get("non_existent_tool")

    def test_unregister_tool(self):
        registry = AgentToolRegistry()
        registry.register_callable("temp_tool", lambda: 42, "Temp tool")
        self.assertTrue(registry.has("temp_tool"))
        removed = registry.unregister("temp_tool")
        self.assertTrue(removed)
        self.assertFalse(registry.has("temp_tool"))
        self.assertFalse(registry.unregister("temp_tool"))


# ==============================================================================
# 2. Argument Validation & Schema Enforcement Tests
# ==============================================================================

class TestToolArgumentValidation(unittest.TestCase):
    """Tests for ToolParameter validation and boundary enforcement."""

    def setUp(self):
        self.tool = AgentTool(
            name="calculate_metric",
            description="Computes software metrics",
            func=lambda metric_name, value, scale=1.0: f"{metric_name}: {value * scale}",
            parameters={
                "metric_name": ToolParameter(name="metric_name", type="string", description="Metric identifier"),
                "value": ToolParameter(name="value", type="number", description="Numeric measurement"),
                "scale": ToolParameter(name="scale", type="number", description="Scale multiplier", required=False, default=1.0),
            },
        )

    def test_valid_arguments_pass_and_populate_defaults(self):
        # Scale omitted; should populate default 1.0
        args = {"metric_name": "cyclomatic_complexity", "value": 15}
        validated = self.tool.validate_arguments(args)
        self.assertEqual(validated["metric_name"], "cyclomatic_complexity")
        self.assertEqual(validated["value"], 15)
        self.assertEqual(validated["scale"], 1.0)

    def test_missing_required_argument_raises_error(self):
        with self.assertRaises(ToolArgumentError) as cm:
            self.tool.validate_arguments({"metric_name": "loc"})
        self.assertIn("Missing required argument 'value'", str(cm.exception))

    def test_type_mismatch_raises_error(self):
        with self.assertRaises(ToolArgumentError) as cm:
            self.tool.validate_arguments({"metric_name": 12345, "value": 10})
        self.assertIn("expected string", str(cm.exception))

    def test_unexpected_extra_arguments_rejected(self):
        with self.assertRaises(ToolArgumentError) as cm:
            self.tool.validate_arguments({"metric_name": "loc", "value": 100, "unauthorized_arg": True})
        self.assertIn("Unexpected arguments provided", str(cm.exception))

    def test_enum_constraint_validation(self):
        tool = AgentTool(
            name="set_log_level",
            description="Sets logger level",
            func=lambda level: level,
            parameters={
                "level": ToolParameter(
                    name="level",
                    type="string",
                    description="Log level",
                    enum_values=["DEBUG", "INFO", "WARNING", "ERROR"],
                )
            },
        )
        self.assertEqual(tool.validate_arguments({"level": "INFO"}), {"level": "INFO"})
        with self.assertRaises(ToolArgumentError) as cm:
            tool.validate_arguments({"level": "VERBOSE"})
        self.assertIn("not in permitted choices", str(cm.exception))


# ==============================================================================
# 3. Controlled Tool Execution & Safety Boundary Tests
# ==============================================================================

class TestControlledToolExecution(unittest.TestCase):
    """Tests for ControlledToolExecutor execution safety, exception handling, and quotas."""

    def setUp(self):
        self.registry = create_default_engineering_tools()
        self.executor = ControlledToolExecutor(registry=self.registry, max_executions_per_run=3)

    def test_successful_tool_execution(self):
        res: ToolExecutionResult = self.executor.execute(
            tool_name="project_metadata_inspector",
            arguments={"category": "safety_boundaries"},
        )
        self.assertEqual(res.status, ToolExecutionStatus.SUCCESS)
        self.assertTrue(res.is_success)
        self.assertIsNone(res.error)
        self.assertIn("safety_boundaries", res.result)
        self.assertGreaterEqual(res.duration_seconds, 0.0)

    def test_tool_exception_captured_without_crash(self):
        def failing_func(arg: str):
            raise ZeroDivisionError("Simulated calculation error")

        self.registry.register(
            AgentTool(
                name="failing_tool",
                description="A tool that fails",
                func=failing_func,
                parameters={"arg": ToolParameter(name="arg", type="string", description="input")},
            )
        )

        res = self.executor.execute(tool_name="failing_tool", arguments={"arg": "test"})
        self.assertEqual(res.status, ToolExecutionStatus.ERROR)
        self.assertFalse(res.is_success)
        self.assertIn("ZeroDivisionError: Simulated calculation error", res.error)

    def test_safety_boundary_blocks_forbidden_commands(self):
        # Injection attempt 1: shell command injection
        res1 = self.executor.execute(
            tool_name="pytest_failure_analyzer",
            arguments={"failure_output": "Traceback: rm -rf /"},
        )
        self.assertEqual(res1.status, ToolExecutionStatus.BLOCKED)
        self.assertIn("forbidden pattern 'rm -rf'", res1.error)

        # Injection attempt 2: eval/exec code injection
        res2 = self.executor.execute(
            tool_name="evidence_search",
            arguments={"query": "eval('import os')"},
        )
        self.assertEqual(res2.status, ToolExecutionStatus.BLOCKED)
        self.assertIn("forbidden pattern 'eval('", res2.error)

    def test_execution_quota_prevents_infinite_loops(self):
        # Max executions is 3
        for i in range(3):
            res = self.executor.execute(tool_name="project_metadata_inspector", arguments={"category": "all"})
            self.assertEqual(res.status, ToolExecutionStatus.SUCCESS)

        # 4th call must be blocked
        res_blocked = self.executor.execute(tool_name="project_metadata_inspector", arguments={"category": "all"})
        self.assertEqual(res_blocked.status, ToolExecutionStatus.BLOCKED)
        self.assertIn("Execution limit exceeded", res_blocked.error)


# ==============================================================================
# 4. Standard Builtin Engineering Tools Tests
# ==============================================================================

class TestBuiltinEngineeringTools(unittest.TestCase):
    """Tests for the safe default AutoOps engineering tools."""

    def test_analyze_pytest_failure(self):
        raw_traceback = """
FAILED tests/test_rag_pipeline.py::test_gemini_routing - TypeError: ProviderManager.generate() got an unexpected keyword argument 'provider'
tests/test_rag_pipeline.py:145: in test_gemini_routing
E   TypeError: ProviderManager.generate() got an unexpected keyword argument 'provider'
"""
        res = analyze_pytest_failure(raw_traceback)
        self.assertEqual(res["status"], "diagnosed")
        self.assertEqual(res["failed_file"], "tests/test_rag_pipeline.py")
        self.assertEqual(res["failed_test"], "test_gemini_routing")
        self.assertEqual(res["exception_type"], "TypeError")
        self.assertEqual(res["failing_line"], 145)

    def test_search_evidence(self):
        res = search_evidence(query="regression baseline", max_results=2)
        self.assertEqual(res["query"], "regression baseline")
        self.assertGreater(res["match_count"], 0)
        top = res["matches"][0]
        self.assertEqual(top["id"], "pytest_baseline")
        self.assertIn("462 tests", top["snippet"])

    def test_summarize_test_failures(self):
        report = """
collected 462 items
tests/test_a.py ..
tests/test_b.py FAILED tests/test_b.py::test_feature
tests/test_c.py FAILED tests/test_c.py::test_other
======================= 2 failed, 460 passed in 9.15s =======================
"""
        res = summarize_test_failures(report)
        self.assertEqual(res["total_tests"], 462)
        self.assertEqual(res["failed_tests"], 2)
        self.assertEqual(res["passed_tests"], 460)
        self.assertEqual(len(res["failing_targets"]), 2)
        self.assertEqual(res["priority_target"], "tests/test_b.py::test_feature")

    def test_inspect_project_metadata(self):
        res = inspect_project_metadata("all")
        self.assertEqual(res["project_name"], "AutoOps")
        self.assertIn("gemini-2.5-flash", res["default_models"]["gemini"])
        self.assertEqual(res["verified_regression_baseline"], 462)


# ==============================================================================
# 5. Provider Function Calling & Mock Integration Tests
# ==============================================================================

class TestProviderFunctionCalling(unittest.TestCase):
    """Tests for GeminiProvider and DeterministicAgentMockProvider function calling."""

    def test_gemini_provider_function_call_parsing(self):
        """Verifies GeminiProvider parses function_call parts into ToolCall objects."""
        mock_client = MagicMock(spec=["models"])
        mock_resp = MagicMock()
        mock_resp.text = ""

        # Construct candidate with function_call part
        mock_part = MagicMock()
        mock_part.text = None
        mock_part.function_call.name = "pytest_failure_analyzer"
        mock_part.function_call.args = {"failure_output": "FAILED test.py::test_one"}
        mock_part.function_call.id = "call_test_123"

        mock_cand = MagicMock()
        mock_cand.content.parts = [mock_part]
        mock_cand.finish_reason = "STOP"
        mock_resp.candidates = [mock_cand]
        mock_resp.usage_metadata = None

        mock_client.models.generate_content.return_value = mock_resp
        prov = GeminiProvider(client=mock_client)

        req = LLMRequest(
            prompt="Analyze this failure",
            tools=[{"name": "pytest_failure_analyzer", "description": "desc", "parameters": {}}],
        )
        resp = prov.generate(req)

        self.assertTrue(resp.has_tool_calls)
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].name, "pytest_failure_analyzer")
        self.assertEqual(resp.tool_calls[0].arguments, {"failure_output": "FAILED test.py::test_one"})
        self.assertEqual(resp.finish_reason, FinishReason.TOOL_CALLS.value)

    def test_deterministic_mock_provider_tool_calling_lifecycle(self):
        """Verifies DeterministicAgentMockProvider simulates tool calls then final plan."""
        prov = DeterministicAgentMockProvider()

        # Turn 1: Request with tools but no tool response
        req1 = LLMRequest(
            prompt="Investigate failure in tests/test_rag_pipeline.py",
            tools=[{"name": "pytest_failure_analyzer", "description": "desc", "parameters": {}}],
        )
        resp1 = prov.generate(req1)
        self.assertTrue(resp1.has_tool_calls)
        self.assertEqual(resp1.finish_reason, FinishReason.TOOL_CALLS.value)
        self.assertEqual(resp1.tool_calls[0].name, "pytest_failure_analyzer")
        self.assertTrue(resp1.metadata.get("is_simulated"))

        # Turn 2: Request containing tool response
        messages = [
            ChatMessage(role="user", content="Investigate failure"),
            ChatMessage(role="model", content="", tool_calls=resp1.tool_calls),
            ChatMessage(
                role="tool",
                content=json.dumps({"status": "diagnosed", "failed_file": "tests/test_rag_pipeline.py"}),
                name="pytest_failure_analyzer",
            ),
        ]
        req2 = LLMRequest(messages=messages, tools=req1.tools)
        resp2 = prov.generate(req2)

        self.assertFalse(resp2.has_tool_calls)
        self.assertEqual(resp2.finish_reason, FinishReason.STOP.value)
        self.assertIn("pytest_failure_analyzer", resp2.text)
        self.assertIn("known_facts", resp2.text)


# ==============================================================================
# 6. Tool-Aware Agent Multi-Turn Orchestration Tests
# ==============================================================================

class TestToolAwarePlanningAgent(unittest.TestCase):
    """Tests for ToolAwarePlanningAgent multi-turn execution and safety."""

    def test_agent_successful_execution_with_mock_provider(self):
        agent = create_tool_planning_agent(provider_name="mock")
        task = AgentTask.create("Investigate failure in tests/test_rag_pipeline.py")

        resp: AgentResponse = agent.execute(task)

        self.assertTrue(resp.is_success)
        self.assertEqual(resp.state, AgentState.COMPLETED)
        self.assertIsNotNone(resp.plan)
        self.assertGreater(len(resp.executed_tools), 0)
        self.assertEqual(resp.executed_tools[0]["tool_name"], "pytest_failure_analyzer")
        self.assertEqual(resp.executed_tools[0]["status"], "success")

        # Telemetry check
        self.assertIsNotNone(resp.execution_record)
        self.assertTrue(resp.execution_record.is_simulated)
        self.assertEqual(resp.execution_record.provider_used, "mock-agent")

        # Verify tool-derived fact incorporated
        self.assertTrue(any("pytest_failure_analyzer" in f for f in resp.known_facts))

    def test_agent_loop_bounding_prevents_infinite_recursion(self):
        """Simulate a rogue provider that always requests tools; agent must terminate at max_iterations."""
        pm = ProviderManager()
        looping_provider = MagicMock(spec=BaseLLMProvider)
        looping_provider.name = "looping_llm"
        looping_provider.generate.return_value = LLMResponse(
            text="",
            provider="looping_llm",
            model="loop-v1",
            finish_reason=FinishReason.TOOL_CALLS.value,
            tool_calls=[ToolCall(name="project_metadata_inspector", arguments={"category": "all"})],
        )
        pm.register_provider("looping_llm", looping_provider, is_default=True)

        agent = ToolAwarePlanningAgent(
            config=AgentConfig(provider_name="looping_llm"),
            provider_manager=pm,
            max_tool_iterations=3,
        )
        agent.initialize()

        task = AgentTask.create("Perform unbounded investigation")
        resp = agent.execute(task)

        self.assertEqual(resp.state, AgentState.COMPLETED)
        self.assertEqual(len(resp.executed_tools), 3)
        self.assertTrue(any("maximum tool call iterations" in u for u in resp.unresolved_issues))

    def test_phase_8_1_backward_compatibility(self):
        """Confirms Phase 8.1 create_planning_agent executes without requiring tools."""
        agent = create_planning_agent(provider_name="mock")
        task = AgentTask.create("Standard architectural plan")
        resp = agent.execute(task)

        self.assertTrue(resp.is_success)
        self.assertEqual(resp.state, AgentState.COMPLETED)
        self.assertIsNotNone(resp.plan)

        # ExecutionStep with associated_tool defaults to None
        step = ExecutionStep(
            step_number=1,
            title="Step 1",
            description="Perform check",
            expected_outcome="Passes validation",
        )
        self.assertIsNone(step.associated_tool)
        self.assertIsNone(step.tool_arguments)


if __name__ == "__main__":
    unittest.main()
