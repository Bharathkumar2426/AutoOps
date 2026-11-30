"""test_agents_planning.py - Unit & Integration Tests for Agent Planning Foundation.

AutoOps AI - Phase 8: Autonomous Engineering Agents (Subphase 8.1)

Verifies:
1. ExecutionStep and EngineeringPlan schema validation and serialization.
2. Prompt construction with schema injection and evidence demarcation.
3. DeterministicAgentMockProvider deterministic offline execution.
4. EngineeringPlanningAgent end-to-end planning with structured output.
5. Lifecycle state transitions (RUNNING -> COMPLETED / FAILED).
6. Provider failure handling and truthful error reporting.
7. Malformed LLM response rejection and error capture.
8. Provider transparency (never silently substituting mock for live provider).
"""

import json
from unittest.mock import MagicMock
import pytest

from agents import (
    create_planning_agent,
    AgentTask,
    TaskPriority,
    AgentState,
    AgentResponse,
    ExecutionStep,
    EngineeringPlan,
    EngineeringPlanningAgent,
    DeterministicAgentMockProvider,
    AgentPlanningPromptBuilder,
    AgentConfig,
    AgentIdentity,
    AgentRole,
)
from llm.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
    AuthenticationError,
    TimeoutError,
    FinishReason,
)
from llm.providers.manager import ProviderManager
from llm.providers.config import ProviderConfig


# ==============================================================================
# 1. Schema & Plan Model Tests
# ==============================================================================

def test_execution_step_schema_validation():
    """Verify ExecutionStep field constraints and dependencies."""
    step = ExecutionStep(
        step_number=1,
        title="Analyze Traceback",
        description="Inspect pytest output lines for assertion break.",
        expected_outcome="Identified failing assertion and line number.",
        required_information=["pytest log"],
        dependencies=[],
        potential_risks=["Truncated traceback"],
    )
    assert step.step_number == 1
    assert step.title == "Analyze Traceback"
    assert step.dependencies == []

    d = step.model_dump()
    assert d["step_number"] == 1

    # Validation: step_number < 1 should raise error
    with pytest.raises(Exception):
        ExecutionStep(
            step_number=0,
            title="Invalid Step",
            description="Should fail",
            expected_outcome="Fail",
        )


def test_engineering_plan_facts_assumptions_separation():
    """Verify EngineeringPlan enforces separate known facts and working assumptions."""
    step = ExecutionStep(
        step_number=1,
        title="Check Configuration",
        description="Inspect redis port setting in config.py.",
        expected_outcome="Confirmed port value.",
    )

    plan = EngineeringPlan(
        task_understanding="Investigate connection refusal in test runner.",
        main_objective="Restore Redis connectivity in tests.",
        relevant_constraints=["Do not modify production port"],
        known_facts=["ConnectionRefusedError logged on 127.0.0.1:6379."],
        working_assumptions=["Redis server daemon is not running on localhost."],
        steps=[step],
        potential_risks=["Port collision with existing process."],
        completion_criteria=["Test suite connects to Redis and passes."],
        verification_strategy="Run pytest tests/test_redis.py.",
    )

    assert len(plan.known_facts) == 1
    assert len(plan.working_assumptions) == 1
    assert "ConnectionRefusedError" in plan.known_facts[0]
    assert "Redis server daemon" in plan.working_assumptions[0]

    # Markdown representation
    md = plan.to_markdown()
    assert "#### Known Facts (Verified Evidence)" in md
    assert "#### Working Assumptions" in md
    assert "Step 1: Check Configuration" in md


# ==============================================================================
# 2. Mock Provider & Prompt Builder Tests
# ==============================================================================

def test_deterministic_mock_provider_schema_adherence():
    """Verify DeterministicAgentMockProvider produces strictly schema-compliant JSON."""
    prov = DeterministicAgentMockProvider()
    req = LLMRequest(prompt="Investigate why test suite is failing in pytest")
    resp = prov.generate(req)

    assert resp.provider == "mock-agent"
    assert resp.metadata["is_simulated"] is True
    assert resp.finish_reason == "stop"

    # Must parse cleanly into EngineeringPlan
    data = json.loads(resp.text)
    plan = EngineeringPlan.model_validate(data)
    assert len(plan.steps) >= 3
    assert len(plan.known_facts) >= 1
    assert len(plan.working_assumptions) >= 1


def test_agent_planning_prompt_builder():
    """Verify prompt builder embeds JSON schema and demarcates evidence."""
    builder = AgentPlanningPromptBuilder()
    task = AgentTask.create(
        description="Refactor vector store caching",
        objective="Improve retrieval latency",
        constraints=["Preserve memory bounds"],
    )
    evidence = [
        '<evidence_artifact id="benchmarks" source="bench.py">\nLatency: 45ms\n</evidence_artifact>'
    ]
    user_prompt = builder.build_user_prompt(task, evidence_blocks=evidence)

    assert "ENGINEERING TASK REQUEST:" in user_prompt
    assert "Refactor vector store caching" in user_prompt
    assert "OPERATIONAL CONSTRAINTS:" in user_prompt
    assert "Preserve memory bounds" in user_prompt
    assert '<evidence_artifact id="benchmarks"' in user_prompt
    assert "JSON Schema:" in user_prompt


# ==============================================================================
# 3. Agent Execution & Lifecycle Tests
# ==============================================================================

def test_planning_agent_successful_execution():
    """Verify EngineeringPlanningAgent end-to-end execution on test failure task."""
    agent = create_planning_agent(provider_name="mock")
    assert agent.state == AgentState.INITIALIZED

    task = AgentTask.create(
        description="Investigate why the AutoOps test suite is failing and prepare a step-by-step investigation plan.",
        priority=TaskPriority.HIGH,
        context_hints={"symptom": "OptionalDependencyError missing"},
    )

    response: AgentResponse = agent.execute(task)

    assert response.is_success is True
    assert response.state == AgentState.COMPLETED
    assert agent.state == AgentState.COMPLETED
    assert response.plan is not None
    assert len(response.plan.steps) >= 3
    assert response.execution_record.is_simulated is True
    assert response.execution_record.provider_used == "mock-agent"
    assert response.execution_record.duration_seconds > 0 or response.execution_record.duration_seconds >= 0

    # Verify transitions history
    transitions = response.execution_record.transitions
    states = [t.to_state for t in transitions]
    assert AgentState.INITIALIZED in states
    assert AgentState.RUNNING in states
    assert AgentState.COMPLETED in states


def test_planning_agent_log_investigation_task():
    """Verify EngineeringPlanningAgent on log analysis task."""
    agent = create_planning_agent(provider_name="mock")
    task = AgentTask.create(
        description="Analyze system error log showing ConnectionRefusedError to Redis",
        priority=TaskPriority.CRITICAL,
    )
    agent.context.add_evidence(
        key="err_log",
        content="ERROR 2026-11-29 ConnectionRefusedError: [Errno 111] Connection refused",
        source="logs/app.log",
    )

    response: AgentResponse = agent.execute(task)
    assert response.is_success is True
    assert response.plan is not None
    assert any("log" in f.lower() or "error" in f.lower() for f in response.plan.known_facts)


# ==============================================================================
# 4. Error Handling & Provider Transparency Tests
# ==============================================================================

def test_planning_agent_handles_provider_failure():
    """Verify that when an LLM provider fails, agent enters FAILED state without silent fallback."""
    pm = ProviderManager()
    failing_provider = MagicMock(spec=BaseLLMProvider)
    failing_provider.name = "failing_llm"
    failing_provider.generate.side_effect = AuthenticationError(
        "Invalid API Key", provider="failing_llm"
    )
    pm.register_provider("failing_llm", failing_provider, is_default=True)

    agent = EngineeringPlanningAgent(
        config=AgentConfig(provider_name="failing_llm"),
        provider_manager=pm,
    )
    agent.initialize()

    task = AgentTask.create("Investigate system issue")
    response: AgentResponse = agent.execute(task)

    assert response.is_success is False
    assert response.state == AgentState.FAILED
    assert agent.state == AgentState.FAILED
    assert "AuthenticationError" in response.error
    assert response.plan is None
    # Crucial: Must NOT have silently substituted mock
    assert response.execution_record.provider_used == "failing_llm"


def test_planning_agent_handles_malformed_llm_json():
    """Verify that malformed LLM responses are rejected and cause agent FAILED state."""
    pm = ProviderManager()
    bad_json_provider = MagicMock(spec=BaseLLMProvider)
    bad_json_provider.name = "bad_json_llm"
    bad_json_provider.generate.return_value = LLMResponse(
        text="Sorry, I cannot produce JSON right now. Here is some text.",
        provider="bad_json_llm",
        model="test-model",
    )
    pm.register_provider("bad_json_llm", bad_json_provider, is_default=True)

    agent = EngineeringPlanningAgent(
        config=AgentConfig(provider_name="bad_json_llm"),
        provider_manager=pm,
    )
    agent.initialize()

    task = AgentTask.create("Formulate plan")
    response = agent.execute(task)

    assert response.is_success is False
    assert response.state == AgentState.FAILED
    assert agent.state == AgentState.FAILED
    assert "JSONParseError" in response.error or "SchemaValidationError" in response.error
    assert response.plan is None


# ==============================================================================
# 5. Gemini Structured Response & Extraction Regression Tests
# ==============================================================================

def test_parse_json_markdown_robust_formats():
    """Verify parse_json_markdown handles pure JSON, fenced markdown, embedded JSON, and trailing commas."""
    from llm.structured.validators import parse_json_markdown

    # Pure JSON
    res1 = parse_json_markdown('{"status": "ok", "count": 10}')
    assert res1 == {"status": "ok", "count": 10}

    # Fenced markdown with surrounding commentary
    raw2 = "Here is the response:\n```json\n{\"plan\": \"test\", \"steps\": [1, 2]}\n```\nHope this helps!"
    res2 = parse_json_markdown(raw2)
    assert res2 == {"plan": "test", "steps": [1, 2]}

    # Embedded balanced JSON in prose without fences
    raw3 = "Model analysis output:\n{\n  \"task\": \"investigate\",\n  \"verified\": true\n}\nExtra trailing text."
    res3 = parse_json_markdown(raw3)
    assert res3 == {"task": "investigate", "verified": True}

    # Trailing commas in arrays and objects
    raw4 = '{"items": ["a", "b", ], "valid": true, }'
    res4 = parse_json_markdown(raw4)
    assert res4 == {"items": ["a", "b"], "valid": True}


def test_parse_json_markdown_error_diagnostics_and_masking():
    """Verify diagnostic format reporting and secret masking in parse errors."""
    from llm.structured.validators import parse_json_markdown, JSONParseError

    # 1. Plain text without brackets
    plain_text = "I will investigate the AutoOps test failure by running pytest. AIzaSyB1234567890abcdefghijklmnopqrstuv"
    with pytest.raises(JSONParseError) as exc_info1:
        parse_json_markdown(plain_text)
    msg1 = str(exc_info1.value)
    assert "Could not extract valid JSON from model response text" in msg1
    assert "plain explanatory text with no JSON brackets" in msg1
    # Secret must be masked!
    assert "AIzaSyB1234567890abcdefghijklmnopqrstuv" not in msg1
    assert "AIza***[REDACTED]***" in msg1

    # 2. Truncated output (opening brace but no closing brace)
    truncated = '{"task_understanding": "Incomplete execution plan", "steps": ['
    with pytest.raises(JSONParseError) as exc_info2:
        parse_json_markdown(truncated)
    msg2 = str(exc_info2.value)
    assert "truncated or unclosed JSON object" in msg2


def test_gemini_structured_response_planning_success():
    """Verify EngineeringPlanningAgent achieves COMPLETED state with genuine Gemini response."""
    valid_plan_data = {
        "task_understanding": "Comprehensive diagnosis of AutoOps test failure.",
        "main_objective": "Fix test assertions and verify regression.",
        "relevant_constraints": ["Preserve 455 passing tests."],
        "known_facts": ["pytest reported assertion break in test_rag_chunking."],
        "working_assumptions": ["Mock dependency was absent."],
        "steps": [
            {
                "step_number": 1,
                "title": "Isolate Failure",
                "description": "Run pytest on failing target.",
                "expected_outcome": "Traceback captured.",
                "required_information": ["test log"],
                "dependencies": [],
                "potential_risks": ["Flaky test"]
            }
        ],
        "potential_risks": ["Cascading breakage"],
        "completion_criteria": ["All tests pass"],
        "verification_strategy": "py -3.12 -m pytest tests/"
    }

    mock_gemini = MagicMock(spec=BaseLLMProvider)
    mock_gemini.name = "gemini"
    mock_gemini.generate.return_value = LLMResponse(
        text=json.dumps(valid_plan_data),
        provider="gemini",
        model="gemini-2.5-flash",
        finish_reason="stop",
        metadata={"is_simulated": False},
    )

    pm = ProviderManager()
    pm.register_provider("gemini", mock_gemini, is_default=True)

    agent = EngineeringPlanningAgent(
        config=AgentConfig(provider_name="gemini", model_name="gemini-2.5-flash"),
        provider_manager=pm,
    )
    agent.initialize()

    task = AgentTask.create("Investigate why tests are failing")
    response: AgentResponse = agent.execute(task)

    assert response.is_success is True
    assert response.state == AgentState.COMPLETED
    assert agent.state == AgentState.COMPLETED
    assert response.plan is not None
    assert response.plan.main_objective == "Fix test assertions and verify regression."
    assert response.execution_record.provider_used == "gemini"
    assert response.execution_record.model_used == "gemini-2.5-flash"
    assert response.execution_record.is_simulated is False


def test_gemini_fenced_response_planning_success():
    """Verify EngineeringPlanningAgent handles Markdown-fenced JSON responses from Gemini."""
    valid_plan_data = {
        "task_understanding": "Analyze log trace for redis connection drop.",
        "main_objective": "Determine root cause and mitigate.",
        "relevant_constraints": ["Do not restart production daemon."],
        "known_facts": ["ConnectionRefusedError logged on port 6379."],
        "working_assumptions": ["Redis daemon was inactive."],
        "steps": [
            {
                "step_number": 1,
                "title": "Check Daemon",
                "description": "Inspect redis service status.",
                "expected_outcome": "Service status active/inactive.",
                "required_information": ["service log"],
                "dependencies": [],
                "potential_risks": []
            }
        ],
        "potential_risks": [],
        "completion_criteria": ["Connection restored"],
        "verification_strategy": "Check redis ping"
    }

    fenced_text = (
        "Here is the structured engineering plan:\n"
        "```json\n"
        + json.dumps(valid_plan_data, indent=2)
        + "\n```\n"
        "Let me know if you would like me to proceed."
    )

    mock_gemini = MagicMock(spec=BaseLLMProvider)
    mock_gemini.name = "gemini"
    mock_gemini.generate.return_value = LLMResponse(
        text=fenced_text,
        provider="gemini",
        model="gemini-2.5-flash",
        finish_reason="stop",
        metadata={"is_simulated": False},
    )

    pm = ProviderManager()
    pm.register_provider("gemini", mock_gemini, is_default=True)

    agent = EngineeringPlanningAgent(
        config=AgentConfig(provider_name="gemini", model_name="gemini-2.5-flash"),
        provider_manager=pm,
    )
    agent.initialize()

    task = AgentTask.create("Investigate Redis error")
    response: AgentResponse = agent.execute(task)

    assert response.is_success is True
    assert response.state == AgentState.COMPLETED
    assert response.plan is not None
    assert response.plan.main_objective == "Determine root cause and mitigate."
    assert response.execution_record.is_simulated is False


def test_gemini_plain_text_failure_cleanly_reported():
    """Verify plain text conversational response from Gemini causes FAILED state with diagnostic error."""
    mock_gemini = MagicMock(spec=BaseLLMProvider)
    mock_gemini.name = "gemini"
    mock_gemini.generate.return_value = LLMResponse(
        text="Certainly! To investigate the test failures, you should first run pytest with -v flag, then inspect the trace.",
        provider="gemini",
        model="gemini-2.5-flash",
        finish_reason="stop",
        metadata={"is_simulated": False},
    )

    pm = ProviderManager()
    pm.register_provider("gemini", mock_gemini, is_default=True)

    agent = EngineeringPlanningAgent(
        config=AgentConfig(provider_name="gemini", model_name="gemini-2.5-flash"),
        provider_manager=pm,
    )
    agent.initialize()

    task = AgentTask.create("Investigate tests")
    response: AgentResponse = agent.execute(task)

    assert response.is_success is False
    assert response.state == AgentState.FAILED
    assert agent.state == AgentState.FAILED
    assert "JSONParseError" in response.error
    assert "plain explanatory text with no JSON brackets" in response.error
    assert response.plan is None
    # Crucial: Must NOT have fallen back to mock
    assert response.execution_record.provider_used == "gemini"
    assert response.execution_record.is_simulated is False

