"""mock_provider.py - Deterministic Mock LLM Provider for Agent Planning.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Provides:
- DeterministicAgentMockProvider: Completely offline, high-fidelity mock provider
  emitting schema-compliant EngineeringPlan JSON responses.
- Explicitly flags all responses as simulated (is_simulated = True).
"""

from typing import Dict, Any, Optional
import json
import re

from llm.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    FinishReason,
    UsageInfo,
    ToolCall,
)
from llm.providers.config import ProviderConfig


class DeterministicAgentMockProvider(BaseLLMProvider):
    """
    Offline deterministic mock provider simulating intelligent agent planning.
    
    Guarantees:
    - Zero external network requests or model downloads.
    - Emits strictly valid JSON adhering to the EngineeringPlan schema.
    - Differentiates test failure, log analysis, and general refactoring tasks.
    - Truthfully attributes execution as simulated.
    """

    def __init__(
        self,
        name: str = "mock-agent",
        model: str = "autoops-mock-planner-v1",
    ) -> None:
        super().__init__(name=name, config=ProviderConfig(provider="mock", model=model))

    def check_availability(self) -> bool:
        return True

    def generate(self, request: LLMRequest) -> LLMResponse:
        prompt_text = request.get_prompt_text()
        prompt_lower = prompt_text.lower()
        messages = request.get_messages()

        # Check for specialized engineering agent prompts (Phase 8.3)
        if "diagnose test failure subtask:" in prompt_lower or "autoops testing agent" in prompt_lower:
            test_findings = {
                "target_test": "tests/test_rag_pipeline.py::test_gemini_routing",
                "failure_type": "TypeError",
                "assertion_details": "ProviderManager.generate() got an unexpected keyword argument 'provider'",
                "failing_file": "tests/test_rag_pipeline.py",
                "failing_line": 84,
                "affected_tests": ["tests/test_rag_pipeline.py::test_gemini_routing"],
                "test_diagnostic_summary": "Test failed with TypeError due to unexpected 'provider' keyword argument passed to ProviderManager.generate().",
            }
            json_text = json.dumps(test_findings, indent=2)
            return LLMResponse(
                text=json_text,
                provider=self.name,
                model=self.config.model or "autoops-mock-planner-v1",
                finish_reason=FinishReason.STOP.value,
                usage=UsageInfo(input_tokens=120, output_tokens=80, total_tokens=200),
                metadata={"is_simulated": True},
            )

        if "analyze system logs subtask:" in prompt_lower or "autoops log analysis agent" in prompt_lower:
            log_findings = {
                "total_log_entries": 42,
                "error_count": 3,
                "warning_count": 1,
                "detected_anomalies": [
                    "ERROR: ProviderManager.generate() failed with TypeError",
                    "CRITICAL: Unhandled keyword parameter 'provider' in request dispatch",
                ],
                "chronological_events": [
                    "10:14:02.100 - Task received by ProviderManager",
                    "10:14:02.105 - TypeError raised: unexpected keyword argument 'provider'",
                    "10:14:02.110 - Test execution aborted",
                ],
                "primary_log_signature": "TypeError: ProviderManager.generate() got an unexpected keyword argument 'provider'",
                "log_analysis_summary": "Parsed 42 log lines; identified 3 error events. Failure cascade initiated by unexpected keyword argument.",
            }
            json_text = json.dumps(log_findings, indent=2)
            return LLMResponse(
                text=json_text,
                provider=self.name,
                model=self.config.model or "autoops-mock-planner-v1",
                finish_reason=FinishReason.STOP.value,
                usage=UsageInfo(input_tokens=140, output_tokens=90, total_tokens=230),
                metadata={"is_simulated": True},
            )

        if "analyze source code subtask:" in prompt_lower or "autoops code analysis agent" in prompt_lower:
            code_findings = {
                "analyzed_modules": ["llm/providers/manager.py", "llm/providers/base.py"],
                "suspect_functions": ["ProviderManager.generate", "BaseLLMProvider.generate"],
                "contract_mismatches": [
                    "ProviderManager.generate() expects LLMRequest object as sole argument, but caller passed 'provider=...' keyword argument."
                ],
                "boundary_observations": [
                    "Caller at tests/test_rag_pipeline.py:84 invoked manager.generate(req, provider='gemini') instead of setting req.provider."
                ],
                "code_analysis_summary": "Identified interface contract mismatch between caller invocation syntax and ProviderManager signature.",
            }
            json_text = json.dumps(code_findings, indent=2)
            return LLMResponse(
                text=json_text,
                provider=self.name,
                model=self.config.model or "autoops-mock-planner-v1",
                finish_reason=FinishReason.STOP.value,
                usage=UsageInfo(input_tokens=130, output_tokens=85, total_tokens=215),
                metadata={"is_simulated": True},
            )

        if "synthesize root cause and remediation subtask:" in prompt_lower or "autoops debugging agent" in prompt_lower:
            debug_findings = {
                "root_cause": (
                    "Caller invoked ProviderManager.generate() with an unsupported 'provider' keyword argument. "
                    "ProviderManager.generate() signature accepts only (request: LLMRequest). "
                    "The caller intended to target the Gemini provider via the request object or manager routing."
                ),
                "confidence_score": 0.98,
                "contributing_factors": [
                    "Recent refactoring moved provider selection into LLMRequest metadata.",
                    "Caller in test suite used legacy keyword argument calling convention.",
                ],
                "recommended_fix": (
                    "Update caller to pass request without redundant keyword arguments, "
                    "or add **kwargs to ProviderManager.generate() with backwards-compatible handling."
                ),
                "suggested_patch": "def generate(self, request: LLMRequest, **kwargs) -> LLMResponse:",
                "verification_steps": [
                    "1. Update caller or add kwargs support in ProviderManager.generate.",
                    "2. Run targeted test to confirm test passes.",
                    "3. Run full AutoOps regression test suite to ensure zero side-effects.",
                ],
                "debugging_summary": "Root cause identified with 98% confidence as caller-callee argument mismatch. Clear remediation path identified.",
            }
            json_text = json.dumps(debug_findings, indent=2)
            return LLMResponse(
                text=json_text,
                provider=self.name,
                model=self.config.model or "autoops-mock-planner-v1",
                finish_reason=FinishReason.STOP.value,
                usage=UsageInfo(input_tokens=180, output_tokens=120, total_tokens=300),
                metadata={"is_simulated": True},
            )

        # Check if function calling tools are exposed in the request
        tools = request.tools or request.metadata.get("tools")
        tool_names = []
        if tools:
            for t in tools:
                if isinstance(t, dict):
                    if "function_declarations" in t:
                        tool_names.extend([fd.get("name") for fd in t["function_declarations"] if isinstance(fd, dict)])
                    elif "name" in t:
                        tool_names.append(t["name"])

        # Check if tool response messages exist in the conversation
        tool_messages = [m for m in messages if m.role == "tool"]

        # If tools are exposed and no tool has been executed yet, issue a simulated tool call
        if tool_names and not tool_messages:
            if "pytest_failure_analyzer" in tool_names:
                call = ToolCall(
                    name="pytest_failure_analyzer",
                    arguments={"failure_output": "FAILED tests/test_rag_pipeline.py::test_gemini_routing - TypeError: ProviderManager.generate() got an unexpected keyword argument 'provider'"},
                    call_id="mock_call_001",
                )
            elif "project_metadata_inspector" in tool_names:
                call = ToolCall(
                    name="project_metadata_inspector",
                    arguments={"category": "all"},
                    call_id="mock_call_002",
                )
            elif "evidence_search" in tool_names:
                call = ToolCall(
                    name="evidence_search",
                    arguments={"query": "regression baseline"},
                    call_id="mock_call_003",
                )
            else:
                call = ToolCall(name=tool_names[0], arguments={}, call_id="mock_call_000")

            return LLMResponse(
                text="",
                provider=self.name,
                model=self.config.model or "autoops-mock-planner-v1",
                finish_reason=FinishReason.TOOL_CALLS.value,
                tool_calls=[call],
                usage=UsageInfo(input_tokens=150, output_tokens=30, total_tokens=180),
                latency_seconds=0.01,
                metadata={"is_simulated": True},
            )

        # Extract tool results if present
        tool_facts = []
        for tm in tool_messages:
            tool_name = tm.name or "tool"
            tool_facts.append(f"[Tool Evidence: {tool_name}] Output: {str(tm.content)[:120]}")

        # Extract evidence artifacts if present in prompt
        artifacts = re.findall(r'<evidence_artifact id="([^"]+)"[^>]*>(.*?)</evidence_artifact>', prompt_text, re.DOTALL)
        artifact_ids = [a[0] for a in artifacts]

        # Extract task text specifically to avoid matching system prompt keywords
        task_match = re.search(r'ENGINEERING TASK REQUEST:\s*(.*?)\s*(?:PRIMARY OBJECTIVE:|$)', prompt_text, re.DOTALL)
        task_text = task_match.group(1).lower() if task_match else prompt_lower

        # Determine task flavor
        is_log_analysis = any(w in task_text for w in ["log", "traceback", "connectionrefused", "timeout", "exception", "error"])
        is_test_failure = any(w in task_text for w in ["test", "pytest", "assertion", "failing", "failure"]) and not is_log_analysis
        is_code_analysis = any(w in task_text for w in ["refactor", "architecture", "module", "class", "function"])

        if is_test_failure:
            plan_data = {
                "task_understanding": (
                    "Investigate and resolve automated test suite failures in the AutoOps repository. "
                    "The plan must isolate failure root causes, correlate assertions with source code, "
                    "and verify regression safety without modifying unrelated components."
                ),
                "main_objective": "Diagnose root cause of test failures and establish a verified fix and regression plan.",
                "relevant_constraints": [
                    "Preserve all existing passing tests across Phase 1-7 baselines.",
                    "Do not alter test assertions merely to achieve passing results.",
                    "Maintain backward compatibility with public APIs.",
                    "Execute tests in a strictly isolated local environment.",
                ],
                "known_facts": [
                    "Test suite execution reported assertion or dependency failures."
                    + (f" Evidence artifacts available: {', '.join(artifact_ids)}." if artifact_ids else ""),
                    "AutoOps full regression suite requires all 437 unit and integration tests to pass.",
                ],
                "working_assumptions": [
                    "Failure may be triggered by environment dependency variations or stale mock state.",
                    "Root cause is localized to recent module integrations rather than core framework primitives.",
                ],
                "steps": [
                    {
                        "step_number": 1,
                        "title": "Isolate Failing Test Targets",
                        "description": "Run pytest with verbose output focusing exclusively on the reported failing test cases.",
                        "expected_outcome": "Precise failure traceback, exception type, and assertion difference recorded.",
                        "required_information": ["pytest failure output", "test file path"],
                        "dependencies": [],
                        "potential_risks": ["Flaky tests exhibiting non-deterministic behavior."],
                    },
                    {
                        "step_number": 2,
                        "title": "Analyze Execution Call Path and Code Boundaries",
                        "description": "Inspect the source code implementation referenced in the traceback lines to identify the exact trigger condition.",
                        "expected_outcome": "Identified discrepancy between expected function contract and actual runtime behavior.",
                        "required_information": ["source module code", "underlying function signatures"],
                        "dependencies": [1],
                        "potential_risks": ["Misinterpreting intentional error-handling guards as bugs."],
                    },
                    {
                        "step_number": 3,
                        "title": "Formulate Minimal Non-Breaking Remediation",
                        "description": "Design a targeted fix that addresses the root cause while preserving all existing component interfaces.",
                        "expected_outcome": "Draft remediation patch with zero impact on unrelated test suites.",
                        "required_information": ["component interface definitions", "Phase regression constraints"],
                        "dependencies": [2],
                        "potential_risks": ["Introducing unintended side effects in downstream callers."],
                    },
                    {
                        "step_number": 4,
                        "title": "Execute Full Regression Verification",
                        "description": "Run the complete AutoOps test suite across all subsystems to confirm 100% passing tests.",
                        "expected_outcome": "All tests pass cleanly with zero regressions and verified deterministic execution.",
                        "required_information": ["full pytest suite", "regression baseline metrics"],
                        "dependencies": [3],
                        "potential_risks": ["Hidden regressions in secondary integrations."],
                    },
                ],
                "potential_risks": [
                    "Cascading test failures if core base classes are modified.",
                    "Environment-dependent behaviors masking genuine logic bugs.",
                ],
                "completion_criteria": [
                    "Targeted failing tests pass deterministically.",
                    "Complete repository regression test suite reports 100% green.",
                    "Zero unauthorized changes to existing datasets or model weights.",
                ],
                "verification_strategy": "Run `py -3.12 -m pytest tests/` and verify that all test cases execute and pass without error.",
            }
        elif is_log_analysis:
            plan_data = {
                "task_understanding": (
                    "Investigate system error logs and exception traces to identify runtime operational incidents, "
                    "quantify failure frequency, and propose diagnostic steps."
                ),
                "main_objective": "Pinpoint log error root causes and formulate actionable mitigation procedures.",
                "relevant_constraints": [
                    "Preserve log stream integrity without truncating raw error entries.",
                    "Strictly distinguish observed log errors from hypothetical causes.",
                ],
                "known_facts": [
                    "Log records contain error-level entries and operational failure messages."
                    + (f" Referenced artifacts: {', '.join(artifact_ids)}." if artifact_ids else ""),
                ],
                "working_assumptions": [
                    "Repeated log errors correlate with an external resource timeout or unhandled exception path.",
                ],
                "steps": [
                    {
                        "step_number": 1,
                        "title": "Parse and Group Error Signatures",
                        "description": "Extract distinct error messages, timestamps, and stack traces from the log evidence.",
                        "expected_outcome": "Grouped inventory of unique error types with occurrence counts.",
                        "required_information": ["raw log files"],
                        "dependencies": [],
                        "potential_risks": ["High volume logs obscuring secondary root causes."],
                    },
                    {
                        "step_number": 2,
                        "title": "Trace Component Origin",
                        "description": "Correlate error signatures with source code modules that originated the logged messages.",
                        "expected_outcome": "Identified source code file and line numbers initiating the failure.",
                        "required_information": ["repository source tree", "call stack traces"],
                        "dependencies": [1],
                        "potential_risks": ["Dynamic dispatch masking actual execution sites."],
                    },
                    {
                        "step_number": 3,
                        "title": "Define Operational Runbook Fix",
                        "description": "Formulate corrective operational actions and configuration parameter tuning.",
                        "expected_outcome": "Documented remediation steps and preventative monitoring alarms.",
                        "required_information": ["service configuration", "runbook docs"],
                        "dependencies": [2],
                        "potential_risks": ["Incorrect configuration defaults leading to service instability."],
                    },
                ],
                "potential_risks": [
                    "Log masking preventing root cause identification.",
                ],
                "completion_criteria": [
                    "Log error root causes documented with supporting evidence.",
                    "Corrective runbook steps validated against configuration.",
                ],
                "verification_strategy": "Simulate log failure scenario and verify that appropriate error handling and recovery execute.",
            }
        else:
            plan_data = {
                "task_understanding": (
                    "Analyze the submitted engineering request and construct an orderly, phased execution plan "
                    "tailored to the AutoOps Intelligent Software Engineering Assistant architecture."
                ),
                "main_objective": "Establish an actionable, evidence-based engineering plan fulfilling the task objectives.",
                "relevant_constraints": [
                    "Respect Phase 8.1 safety boundaries (no code execution or file mutations).",
                    "Maintain backward compatibility with Phase 1-7 components.",
                ],
                "known_facts": [
                    "Engineering task request ingested into AutoOps agent context.",
                ],
                "working_assumptions": [
                    "Required repository context is available within local project files.",
                ],
                "steps": [
                    {
                        "step_number": 1,
                        "title": "Inspect Repository Context and Dependencies",
                        "description": "Examine relevant files, interfaces, and architecture documentation.",
                        "expected_outcome": "Documented baseline understanding of current component capabilities.",
                        "required_information": ["project files", "architecture documentation"],
                        "dependencies": [],
                        "potential_risks": ["Incomplete context leading to misaligned design."],
                    },
                    {
                        "step_number": 2,
                        "title": "Formulate Phased Implementation Architecture",
                        "description": "Design modular abstractions and interfaces satisfying task requirements.",
                        "expected_outcome": "Detailed design specification with clear component boundaries.",
                        "required_information": ["design patterns", "existing module conventions"],
                        "dependencies": [1],
                        "potential_risks": ["Over-engineering or introducing unnecessary complexity."],
                    },
                    {
                        "step_number": 3,
                        "title": "Establish Verification and Test Matrix",
                        "description": "Define unit and integration test criteria ensuring complete regression safety.",
                        "expected_outcome": "Comprehensive test plan covering sunny-day, boundary, and failure cases.",
                        "required_information": ["pytest test harness", "regression baseline"],
                        "dependencies": [2],
                        "potential_risks": ["Gaps in test coverage allowing regressions to pass unnoticed."],
                    },
                ],
                "potential_risks": [
                    "Architectural scope creep exceeding Phase boundaries.",
                ],
                "completion_criteria": [
                    "Structured plan satisfies all stated task objectives.",
                    "All dependencies and execution steps are clearly sequenced.",
                ],
                "verification_strategy": "Cross-check planned steps against project requirements and run relevant test suites.",
            }

        if tool_facts and "known_facts" in plan_data:
            plan_data["known_facts"].extend(tool_facts)

        json_text = json.dumps(plan_data, indent=2)

        return LLMResponse(
            text=json_text,
            provider=self.name,
            model=self.config.model or "autoops-mock-planner-v1",
            finish_reason=FinishReason.STOP.value,
            usage=UsageInfo(
                input_tokens=len(prompt_text.split()),
                output_tokens=len(json_text.split()),
                total_tokens=len(prompt_text.split()) + len(json_text.split()),
            ),
            metadata={
                "provider": self.name,
                "model": self.config.model or "autoops-mock-planner-v1",
                "is_simulated": True,
            },
        )
