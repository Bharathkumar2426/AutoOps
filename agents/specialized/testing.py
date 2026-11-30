"""testing.py - Specialized Testing Agent.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.3)

Provides:
- TestingAgent: Specialized engineering agent dedicated to diagnosing test suite failures,
  analyzing stack traces, isolating assertion discrepancies, and mapping failing test boundaries.
"""

from typing import Optional, Dict, Any, List
import re
import json

from llm.providers.manager import ProviderManager
from ..core.identity import AgentIdentity, AgentConfig, AgentRole
from ..collaboration.context import SubTask
from ..tools.registry import AgentToolRegistry
from .base import SpecializedAgent


class TestingAgent(SpecializedAgent):
    """
    Specialized agent investigating software test failures.
    
    Responsibilities:
    - Parses pytest/unit test execution reports and failure traces.
    - Utilizes `pytest_failure_analyzer` tool when registered.
    - Isolates exact failing assertions, parameters, and exception types.
    - Formulates structured test diagnostic findings.
    """
    __test__ = False

    def __init__(
        self,
        identity: Optional[AgentIdentity] = None,
        config: Optional[AgentConfig] = None,
        provider_manager: Optional[ProviderManager] = None,
        tool_registry: Optional[AgentToolRegistry] = None,
    ) -> None:
        agent_identity = identity or AgentIdentity(
            name="TestingAgent",
            role=AgentRole.TESTING_ENGINEER,
            description="Specialized agent diagnosing test suite failures, stack traces, and assertions.",
            capabilities=[
                "test_failure_analysis",
                "stack_trace_parsing",
                "assertion_isolation",
                "test_boundary_mapping",
            ],
        )
        super().__init__(
            identity=agent_identity,
            config=config,
            provider_manager=provider_manager,
            tool_registry=tool_registry,
        )

    def _process_subtask(
        self,
        subtask: SubTask,
        scoped_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Analyzes test failures from scoped evidence."""
        evidence = scoped_context.get("relevant_evidence", {})

        # Extract test failure output from evidence
        raw_output = ""
        for k in ("pytest_output", "test_failure_output", "test_results", "logs"):
            if k in evidence:
                val = evidence[k]
                raw_output = val if isinstance(val, str) else json.dumps(val, indent=2)
                break

        if not raw_output:
            raw_output = subtask.description

        # Try tool execution if registered
        tool_analysis = None
        if self.tool_registry and self.tool_registry.has_tool("pytest_failure_analyzer"):
            try:
                tool = self.tool_registry.get("pytest_failure_analyzer")
                tool_analysis = tool.execute(failure_output=raw_output)
            except Exception:
                pass

        # Query LLM for deep reasoning
        system_inst = (
            "You are the AutoOps Testing Agent. Your role is to diagnose software test failures, "
            "isolate failing assertions, stack traces, and test boundaries. "
            "Respond ONLY with a valid JSON object matching the requested schema."
        )
        prompt = (
            f"DIAGNOSE TEST FAILURE SUBTASK:\n"
            f"Subtask Title: {subtask.title}\n"
            f"Description: {subtask.description}\n\n"
            f"TEST FAILURE EVIDENCE:\n{raw_output[:3000]}\n\n"
            + (f"TOOL ANALYSIS:\n{json.dumps(tool_analysis, indent=2)}\n\n" if tool_analysis else "")
            + "Return JSON with schema:\n"
            "{\n"
            '  "target_test": "<test_file_and_function>",\n'
            '  "failure_type": "<AssertionError|TypeError|ValueError|etc>",\n'
            '  "assertion_details": "<detailed assertion or exception message>",\n'
            '  "failing_file": "<file_path>",\n'
            '  "failing_line": <line_number_or_null>,\n'
            '  "affected_tests": ["<test_name>"],\n'
            '  "test_diagnostic_summary": "<diagnostic summary>"\n'
            "}"
        )

        llm_findings = self._query_llm(prompt=prompt, system_instruction=system_inst)
        if llm_findings and isinstance(llm_findings, dict) and "target_test" in llm_findings:
            if tool_analysis:
                llm_findings["tool_analysis"] = tool_analysis
            return llm_findings

        # Deterministic extraction fallback
        return self._extract_deterministic_findings(raw_output, tool_analysis)

    def _extract_deterministic_findings(
        self,
        raw_output: str,
        tool_analysis: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Extracts structured test diagnostic findings deterministically."""
        target_test = "tests/test_unknown.py"
        failure_type = "AssertionError"
        assertion_details = "Test assertion failed."
        failing_file = "unknown"
        failing_line = None
        affected_tests = []

        # Find FAILED pattern
        failed_match = re.search(r"FAILED\s+([^\s:]+)::([^\s\-]+)", raw_output)
        if failed_match:
            failing_file = failed_match.group(1)
            test_fn = failed_match.group(2)
            target_test = f"{failing_file}::{test_fn}"
            affected_tests.append(target_test)

        # Exception type and message
        exc_match = re.search(r"([A-Za-z_]+Error|Exception):\s*(.*)", raw_output)
        if exc_match:
            failure_type = exc_match.group(1)
            assertion_details = exc_match.group(2).strip()

        # Line number from traceback
        line_match = re.search(r'File "([^"]+)", line (\d+)', raw_output)
        if line_match:
            failing_file = line_match.group(1)
            failing_line = int(line_match.group(2))

        return {
            "target_test": target_test,
            "failure_type": failure_type,
            "assertion_details": assertion_details,
            "failing_file": failing_file,
            "failing_line": failing_line,
            "affected_tests": affected_tests or [target_test],
            "test_diagnostic_summary": f"Detected {failure_type} in {target_test}: {assertion_details}",
            "tool_analysis": tool_analysis,
        }
