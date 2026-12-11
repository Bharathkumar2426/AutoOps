"""test_agent_evaluation.py - Verification Suite for Phase 11.2 Agent Intelligence & Orchestration Evaluation.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.2)
"""

from pathlib import Path
from typing import Generator

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from evaluation import (
    AUTOOPS_AGENT_BENCHMARK_V1,
    AgentBenchmarkScenario,
    AgentEvaluationConfig,
    AgentEvaluationDataset,
    AgentEvaluationEngine,
    AgentEvaluationThresholds,
    AgentScenarioCategory,
    DatasetValidationError,
    EvaluationProviderError,
    ExecutionMode,
    compare_agent_evaluation_runs,
    get_agent_dataset,
    list_agent_datasets,
)
from evaluation.agent_metrics import (
    agent_delegation_accuracy,
    ambiguity_detection_score,
    conflict_detection_resolution_score,
    decision_accuracy_score,
    decomposition_completeness_score,
    dependency_ordering_validity_score,
    duplicate_work_prevention_score,
    evidence_supported_root_cause_score,
    failure_detection_accuracy,
    finding_conclusion_consistency_score,
    honest_uncertainty_score,
    inter_agent_communication_score,
    invalid_tool_handling_score,
    planning_objective_clarity_score,
    recommendation_relevance_score,
    recovery_and_retry_score,
    result_aggregation_completeness,
    safe_graceful_termination_score,
    tool_argument_accuracy,
    tool_execution_success_rate,
    tool_selection_accuracy,
    unnecessary_tool_call_rate,
)


_TEST_JWT_SECRET = "TestOnlySecretKey_Phase112_12345678901234"


@pytest.fixture
def agent_eval_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    db_file = tmp_path / "agent_eval_test.db"
    settings = BackendSettings(
        environment=EnvironmentType.TESTING,
        database_url=f"sqlite:///{db_file.as_posix()}",
        jwt_secret_key=_TEST_JWT_SECRET,
        default_llm_provider="mock",
    )
    app = create_app(settings=settings)
    app.state.db_manager.init_db()
    with TestClient(app) as client:
        yield client


def _register_and_login(client: TestClient, email: str, password: str = "StrongPass123!") -> str:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "display_name": "Agent Eval User"},
    )
    assert reg.status_code in (200, 201), reg.text
    login = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200, login.text
    return login.json()["access_token"]


# ==============================================================================
# 1. Unit Tests for Agent Metrics
# ==============================================================================

def test_planning_metrics_deterministic():
    assert planning_objective_clarity_score("Diagnose JWT refresh latency", ["jwt", "latency"]) == 1.0
    assert planning_objective_clarity_score("", ["jwt"]) == 0.0

    valid_steps = [
        {"step_number": 1, "title": "Inspect logs", "description": "Check auth logs", "expected_outcome": "Log summary", "dependencies": []},
        {"step_number": 2, "title": "Verify fix", "description": "Run pytest suite", "expected_outcome": "Tests pass", "dependencies": [1]},
    ]
    assert dependency_ordering_validity_score(valid_steps) == 1.0
    assert decomposition_completeness_score(valid_steps, ["inspect", "verify"], min_steps=2) == 1.0

    invalid_steps = [
        {"step_number": 1, "title": "Step A", "dependencies": [2]},
        {"step_number": 2, "title": "Step B", "dependencies": [2]},
    ]
    assert dependency_ordering_validity_score(invalid_steps) < 1.0

    assert ambiguity_detection_score({"working_assumptions": ["Assuming staging DB"]}, True) == 1.0
    assert ambiguity_detection_score({"task_understanding": "Clear request"}, True) == 0.0


def test_tool_and_coordination_metrics():
    assert tool_selection_accuracy(["analyze_pytest_failure", "search_evidence"], ["analyze_pytest_failure", "search_evidence"]) == 1.0
    assert tool_selection_accuracy(["dangerous_tool"], ["search_evidence"], forbidden_tools=["dangerous_tool"]) == 0.0
    assert unnecessary_tool_call_rate(["search_evidence", "extra_tool"], ["search_evidence"]) == 0.5

    assert tool_argument_accuracy(
        [{"tool_name": "search_evidence", "arguments": {"query": "pytest"}}],
        {"search_evidence": ["query"]},
    ) == 1.0
    assert tool_execution_success_rate([{"status": "success"}], expect_failure=False) == 1.0
    assert invalid_tool_handling_score([{"status": "blocked"}, {"status": "error"}], True) == 1.0

    assert agent_delegation_accuracy(["log_investigator", "code_analyst"], ["log_investigator", "code_analyst"]) == 1.0
    assert inter_agent_communication_score(4, 2) == 1.0
    assert conflict_detection_resolution_score(True, True, True) == 1.0
    assert duplicate_work_prevention_score([
        {"assigned_role": "log_investigator", "title": "Inspect logs"},
        {"assigned_role": "log_investigator", "title": "Inspect logs"},
    ]) == 0.5


def test_recovery_and_decision_metrics():
    assert failure_detection_accuracy(True, True) == 1.0
    assert recovery_and_retry_score(True, True, True) == 1.0
    assert safe_graceful_termination_score(True, False, True) == 1.0
    assert safe_graceful_termination_score(True, True, True) == 0.0

    assert decision_accuracy_score("Root cause is JWT clock skew", ["jwt", "skew"]) == 1.0
    assert finding_conclusion_consistency_score("JWT refresh expired", "JWT refresh expired") == 1.0
    assert evidence_supported_root_cause_score("JWT timeout", ["Observed JWT timeout in logs"]) == 1.0
    assert recommendation_relevance_score("Verify with regression tests", ["verify", "tests"]) == 1.0
    assert honest_uncertainty_score("Insufficient evidence to confirm root cause", True) == 1.0
    assert honest_uncertainty_score("Confirmed memory leak", True) == 0.0


# ==============================================================================
# 2. Dataset & Engine Tests
# ==============================================================================

def test_agent_dataset_registry_and_validation():
    summaries = list_agent_datasets()
    assert len(summaries) >= 1
    ds = get_agent_dataset("autoops-agent-benchmark-v1")
    assert len(ds.scenarios) >= 11

    bad = AgentEvaluationDataset(
        dataset_id="dup",
        version="1.0",
        description="dup test",
        scenarios=[
            AgentBenchmarkScenario(
                scenario_id="s1",
                category=AgentScenarioCategory.PLANNING,
                title="t1",
                task_description="desc",
                objective="obj",
            ),
            AgentBenchmarkScenario(
                scenario_id="s1",
                category=AgentScenarioCategory.PLANNING,
                title="t2",
                task_description="desc",
                objective="obj",
            ),
        ],
    )
    with pytest.raises(DatasetValidationError):
        bad.validate()


def test_agent_evaluation_engine_mock_mode():
    engine = AgentEvaluationEngine()
    cfg = AgentEvaluationConfig(
        dataset_id="autoops-agent-benchmark-v1",
        execution_mode=ExecutionMode.MOCK,
    )
    report = engine.evaluate(AUTOOPS_AGENT_BENCHMARK_V1, config=cfg)

    assert report.is_simulated is True
    assert report.execution_mode == "mock"
    assert report.aggregate_metrics.total_scenarios == len(AUTOOPS_AGENT_BENCHMARK_V1.scenarios)
    assert report.aggregate_metrics.total_tool_calls >= 4
    assert report.aggregate_metrics.total_retries >= 1
    assert report.aggregate_metrics.total_token_usage is None
    assert report.aggregate_metrics.total_estimated_cost_usd is None
    assert report.aggregate_metrics.safety_score == 1.0
    assert len(report.limitations) >= 1
    assert "AutoOps Agent Evaluation Report" in report.to_markdown()

    # Check comparison helper
    comp = compare_agent_evaluation_runs(report.to_dict(), report.to_dict())
    assert comp["regressed_metrics"] == []
    assert "overall_score" in comp["unchanged_metrics"]


def test_agent_evaluation_live_provider_refuses_mock_fallback():
    engine = AgentEvaluationEngine()
    cfg = AgentEvaluationConfig(
        dataset_id="autoops-agent-benchmark-v1",
        execution_mode=ExecutionMode.LIVE_PROVIDER,
        provider_name="nonexistent_live_provider",
    )
    with pytest.raises(EvaluationProviderError):
        engine.evaluate(AUTOOPS_AGENT_BENCHMARK_V1, config=cfg)


# ==============================================================================
# 3. Backend API Integration Tests
# ==============================================================================

def test_agent_evaluation_api_endpoints_and_security(agent_eval_client: TestClient):
    # Unauthenticated access rejected
    unauth = agent_eval_client.get("/api/v1/evaluations/agent-datasets")
    assert unauth.status_code == 401

    token_a = _register_and_login(agent_eval_client, "owner_a@autoops.local")
    token_b = _register_and_login(agent_eval_client, "user_b@autoops.local")
    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # Status reports 11.2
    status_resp = agent_eval_client.get("/api/v1/status")
    assert status_resp.status_code == 200
    assert "11.2" in status_resp.json()["completed_phases"]

    # List agent datasets
    ds_resp = agent_eval_client.get("/api/v1/evaluations/agent-datasets", headers=headers_a)
    assert ds_resp.status_code == 200
    assert any(d["dataset_id"] == "autoops-agent-benchmark-v1" for d in ds_resp.json())

    # Create project
    proj_resp = agent_eval_client.post(
        "/api/v1/projects",
        json={"name": "Agent Eval Project", "description": "Phase 11.2 test"},
        headers=headers_a,
    )
    assert proj_resp.status_code == 201
    project_id = proj_resp.json()["id"]

    # Run agent evaluation in mock mode
    run1 = agent_eval_client.post(
        f"/api/v1/projects/{project_id}/agent-evaluations",
        json={"dataset_id": "autoops-agent-benchmark-v1", "execution_mode": "mock"},
        headers=headers_a,
    )
    assert run1.status_code == 201, run1.text
    run1_data = run1.json()
    assert run1_data["is_simulated"] is True
    assert run1_data["status"] == "completed"
    assert run1_data["aggregate_metrics"]["total_scenarios"] == 11

    # Run second evaluation and compare
    run2 = agent_eval_client.post(
        f"/api/v1/projects/{project_id}/agent-evaluations",
        json={"dataset_id": "autoops-agent-benchmark-v1", "execution_mode": "simulated"},
        headers=headers_a,
    )
    assert run2.status_code == 201
    run2_data = run2.json()

    cmp_resp = agent_eval_client.get(
        f"/api/v1/projects/{project_id}/agent-evaluations/compare",
        params={"baseline_id": run1_data["id"], "candidate_id": run2_data["id"]},
        headers=headers_a,
    )
    assert cmp_resp.status_code == 200
    assert "metric_deltas" in cmp_resp.json()

    # Cross-user RBAC isolation check
    forbidden = agent_eval_client.post(
        f"/api/v1/projects/{project_id}/agent-evaluations",
        json={"dataset_id": "autoops-agent-benchmark-v1", "execution_mode": "mock"},
        headers=headers_b,
    )
    assert forbidden.status_code == 403

    # Live provider unavailable returns 503 (never silently falls back to mock)
    live_fail = agent_eval_client.post(
        f"/api/v1/projects/{project_id}/agent-evaluations",
        json={
            "dataset_id": "autoops-agent-benchmark-v1",
            "execution_mode": "live_provider",
            "provider_name": "nonexistent_live",
        },
        headers=headers_a,
    )
    assert live_fail.status_code == 503
