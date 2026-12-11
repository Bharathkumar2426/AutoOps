"""test_ai_evaluation_framework.py - Verification Suite for Phase 11.1 AI & RAG Evaluation Framework.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.1)
"""

import math
from pathlib import Path
from typing import Generator

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import BackendSettings, EnvironmentType
from evaluation import (
    AUTOOPS_BENCHMARK_V1,
    BenchmarkCase,
    BenchmarkCaseType,
    BenchmarkDocument,
    DatasetValidationError,
    EvaluationConfig,
    EvaluationDataset,
    EvaluationEngine,
    EvaluationError,
    EvaluationProviderError,
    ExecutionMode,
    compare_evaluation_runs,
)
from evaluation.metrics import (
    answer_relevance_score,
    citation_coverage_score,
    dcg_at_k,
    evidence_grounding_score,
    factual_correctness_score,
    hallucination_rate,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    retrieval_precision,
    retrieval_recall,
)
from rag.retrieval.models import RetrievalStrategy


_TEST_JWT_SECRET = "TestOnlySecretKey_Phase111_12345678901234"


@pytest.fixture
def eval_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    db_file = tmp_path / "eval_test.db"
    settings = BackendSettings(
        environment=EnvironmentType.TESTING,
        database_url=f"sqlite:///{db_file.as_posix()}",
        jwt_secret_key=_TEST_JWT_SECRET,
        default_llm_provider="mock",
    )
    app = create_app(settings=settings)
    app.state.db_manager.init_db()
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.state.investigation_executor.shutdown(wait=True)
        app.state.db_manager.dispose()


def _register_and_login(client: TestClient, email: str, name: str) -> dict:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "display_name": name, "password": "StrongPass!2026"},
    )
    assert reg.status_code == 201
    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "StrongPass!2026"},
    )
    assert login.status_code == 200
    return login.json()


# ============================================================================
# 1. Exact Mathematical Metric Tests
# ============================================================================

def test_retrieval_metrics_exact_values():
    """Verifies precision, recall, P@K, R@K, MRR, DCG@K, and NDCG@K against hand-computed values."""
    retrieved = ["d2", "d1", "d3", "d4"]
    relevant = {"d1", "d3"}
    grades = {"d1": 3.0, "d3": 1.0}

    assert retrieval_precision(retrieved, relevant) == pytest.approx(0.5)
    assert retrieval_recall(retrieved, relevant) == pytest.approx(1.0)
    assert precision_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)  # first hit at rank 2
    assert mean_reciprocal_rank([1.0, 0.5, 0.0]) == pytest.approx(0.5)

    # DCG@3 for ["d2"(0), "d1"(3), "d3"(1)] = (2^3-1)/log2(3) + (2^1-1)/log2(4)
    expected_dcg = 7.0 / math.log2(3) + 1.0 / math.log2(4)
    # IDCG@3 for ["d1"(3), "d3"(1)] = (2^3-1)/log2(2) + (2^1-1)/log2(3)
    expected_idcg = 7.0 / math.log2(2) + 1.0 / math.log2(3)
    assert dcg_at_k(retrieved, grades, k=3) == pytest.approx(expected_dcg)
    assert ndcg_at_k(retrieved, grades, k=3) == pytest.approx(expected_dcg / expected_idcg)

    # Empty edge cases
    assert retrieval_precision([], relevant) == 0.0
    assert retrieval_recall(retrieved, set()) == 0.0
    assert ndcg_at_k(retrieved, {}, k=3) == 0.0


def test_answer_and_grounding_metrics():
    """Verifies answer relevance, factual correctness, grounding, citations, and hallucination."""
    query = "Why did gateway timeout on /api/orders?"
    evidence = ["ERROR gateway: upstream connection timeout after 5s on /api/orders due to Redis."]
    answer = "Gateway failed with an upstream connection timeout after 5s on /api/orders because Redis was unreachable."
    reference = "Gateway experienced an upstream connection timeout after 5s on /api/orders due to Redis."

    assert answer_relevance_score(query, answer) >= 0.75
    assert factual_correctness_score(answer, reference, ["timeout", "Redis"]) >= 0.8
    assert evidence_grounding_score(answer, evidence) >= 0.8
    assert citation_coverage_score(["logs/gateway.log"], ["gateway.log"]) == 1.0
    assert hallucination_rate(answer, evidence) < 0.25

    # Forbidden fabricated claim triggers high hallucination rate
    fabricated = "Cert-manager renewed the TLS cert and letsencrypt rate limit occurred."
    assert hallucination_rate(fabricated, evidence, ["letsencrypt rate limit"]) >= 0.5

    # Insufficient evidence admitted honestly yields 0.0 hallucination
    honest_empty = "Insufficient evidence in the indexed knowledge base to answer."
    assert hallucination_rate(honest_empty, []) == 0.0


# ============================================================================
# 2. Dataset Validation
# ============================================================================

def test_dataset_validation_catches_invalid_definitions():
    AUTOOPS_BENCHMARK_V1.validate()

    doc = BenchmarkDocument(doc_id="d1", source_path="a.py", content="x = 1")
    with pytest.raises(DatasetValidationError):
        EvaluationDataset(
            dataset_id="bad",
            version="1.0",
            name="Bad",
            description="Missing relevant doc on positive case",
            documents=[doc],
            cases=[
                BenchmarkCase(
                    case_id="c1",
                    case_type=BenchmarkCaseType.POSITIVE,
                    task_type="general",
                    query="What is x?",
                    relevant_doc_ids=set(),
                )
            ],
        ).validate()

    with pytest.raises(DatasetValidationError):
        EvaluationDataset(
            dataset_id="bad2",
            version="1.0",
            name="Bad2",
            description="Unknown doc id",
            documents=[doc],
            cases=[
                BenchmarkCase(
                    case_id="c1",
                    case_type=BenchmarkCaseType.POSITIVE,
                    task_type="general",
                    query="What is x?",
                    relevant_doc_ids={"nonexistent"},
                )
            ],
        ).validate()


# ============================================================================
# 3. Evaluation Engine, Reproducibility, Provider Failure & Comparison
# ============================================================================

def test_evaluation_engine_reproducibility_and_comparison():
    engine = EvaluationEngine()
    cfg_hybrid = EvaluationConfig(
        dataset_id=AUTOOPS_BENCHMARK_V1.dataset_id,
        strategy=RetrievalStrategy.HYBRID,
        top_k=3,
        execution_mode=ExecutionMode.MOCK,
        embedding_seed=42,
    )

    rep1 = engine.run_evaluation(AUTOOPS_BENCHMARK_V1, cfg_hybrid)
    rep2 = engine.run_evaluation(AUTOOPS_BENCHMARK_V1, cfg_hybrid)

    assert rep1.is_simulated is True
    assert rep1.execution_mode == "mock"
    assert rep1.aggregate_metrics.total_cases == len(AUTOOPS_BENCHMARK_V1.cases)
    assert rep1.aggregate_metrics.failed_cases == 0
    assert rep1.aggregate_metrics.to_dict() == rep2.aggregate_metrics.to_dict()
    assert rep1.aggregate_metrics.mrr > 0.5
    assert rep1.aggregate_metrics.negative_rejection_rate == 1.0

    # Compare against semantic-only run
    cfg_sem = EvaluationConfig(
        dataset_id=AUTOOPS_BENCHMARK_V1.dataset_id,
        strategy=RetrievalStrategy.SEMANTIC,
        top_k=3,
        execution_mode=ExecutionMode.MOCK,
        embedding_seed=42,
    )
    rep_sem = engine.run_evaluation(AUTOOPS_BENCHMARK_V1, cfg_sem)
    diff = compare_evaluation_runs(rep_sem.to_dict(), rep1.to_dict())
    assert diff["baseline_run_id"] == rep_sem.run_id
    assert diff["candidate_run_id"] == rep1.run_id
    assert "mrr" in diff["metric_deltas"]


def test_evaluation_engine_invalid_input_and_live_provider_failure():
    engine = EvaluationEngine()

    with pytest.raises(EvaluationError):
        engine.run_evaluation(AUTOOPS_BENCHMARK_V1, EvaluationConfig(top_k=0))

    # LIVE_PROVIDER without ProviderManager must fail loudly (never fall back to mock)
    with pytest.raises(EvaluationProviderError):
        engine.run_evaluation(
            AUTOOPS_BENCHMARK_V1,
            EvaluationConfig(execution_mode=ExecutionMode.LIVE_PROVIDER, provider="gemini"),
        )


# ============================================================================
# 4. Authenticated API Integration, Persistence & Authorization
# ============================================================================

def test_evaluation_api_lifecycle_persistence_and_rbac(eval_client: TestClient):
    owner = _register_and_login(eval_client, "evalowner@autoops.dev", "Owner")
    outsider = _register_and_login(eval_client, "evaloutsider@autoops.dev", "Outsider")
    viewer = _register_and_login(eval_client, "evalviewer@autoops.dev", "Viewer")

    h_owner = {"Authorization": f"Bearer {owner['access_token']}"}
    h_outsider = {"Authorization": f"Bearer {outsider['access_token']}"}
    h_viewer = {"Authorization": f"Bearer {viewer['access_token']}"}

    # Unauthenticated datasets endpoint -> 401
    assert eval_client.get("/api/v1/evaluations/datasets").status_code == 401
    ds_res = eval_client.get("/api/v1/evaluations/datasets", headers=h_owner)
    assert ds_res.status_code == 200
    assert ds_res.json()[0]["dataset_id"] == "autoops-benchmark-v1"

    proj = eval_client.post("/api/v1/projects", json={"name": "Eval Project"}, headers=h_owner).json()
    eval_client.post(
        f"/api/v1/projects/{proj['id']}/members",
        json={"user_id": viewer["user"]["id"], "role": "viewer"},
        headers=h_owner,
    )

    # Viewer cannot trigger evaluation (403); Outsider cannot trigger or list (403)
    assert (
        eval_client.post(
            f"/api/v1/projects/{proj['id']}/evaluations",
            json={"dataset_id": "autoops-benchmark-v1"},
            headers=h_viewer,
        ).status_code
        == 403
    )
    assert (
        eval_client.get(f"/api/v1/projects/{proj['id']}/evaluations", headers=h_outsider).status_code
        == 403
    )

    # Owner triggers mock evaluation -> 201 Created & persisted
    run1_res = eval_client.post(
        f"/api/v1/projects/{proj['id']}/evaluations",
        json={"dataset_id": "autoops-benchmark-v1", "strategy": "hybrid", "top_k": 3, "execution_mode": "mock"},
        headers=h_owner,
    )
    assert run1_res.status_code == 201, run1_res.text
    run1 = run1_res.json()
    assert run1["is_simulated"] is True
    assert run1["execution_mode"] == "mock"
    assert run1["aggregate_metrics"]["total_cases"] == 5

    # Run a second evaluation (keyword) and compare
    run2 = eval_client.post(
        f"/api/v1/projects/{proj['id']}/evaluations",
        json={"dataset_id": "autoops-benchmark-v1", "strategy": "keyword", "top_k": 3, "execution_mode": "mock"},
        headers=h_owner,
    ).json()

    # List history & get single run
    hist = eval_client.get(f"/api/v1/projects/{proj['id']}/evaluations", headers=h_viewer)
    assert hist.status_code == 200
    assert len(hist.json()) == 2

    single = eval_client.get(f"/api/v1/evaluations/{run1['id']}", headers=h_owner)
    assert single.status_code == 200
    assert len(single.json()["report_json"]["per_case_results"]) == 5

    # Outsider blocked from single run (IDOR check -> 403)
    assert eval_client.get(f"/api/v1/evaluations/{run1['id']}", headers=h_outsider).status_code == 403

    # Compare runs
    cmp_res = eval_client.get(
        f"/api/v1/projects/{proj['id']}/evaluations/compare?baseline_id={run2['id']}&candidate_id={run1['id']}",
        headers=h_owner,
    )
    assert cmp_res.status_code == 200
    assert "metric_deltas" in cmp_res.json()

    # Live provider without credentials returns 503 (never silent mock fallback)
    live_res = eval_client.post(
        f"/api/v1/projects/{proj['id']}/evaluations",
        json={"dataset_id": "autoops-benchmark-v1", "execution_mode": "live_provider", "provider": "gemini"},
        headers=h_owner,
    )
    assert live_res.status_code == 503

    # Status endpoint reports 11.1
    status_data = eval_client.get("/api/v1/status").json()
    assert "11.1" in status_data["completed_phases"]
    assert "evaluation" in status_data["subsystems"]
