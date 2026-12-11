"""engine.py - Reusable AI & RAG Evaluation Engine and Run Comparator.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.1)

Reuses existing Phase 7 RAG (RAGIndexingPipeline, RetrievalService, RAGPipeline)
and Phase 6 ProviderManager without duplicating infrastructure.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import enum
import time
from typing import Any, Dict, List, Optional
import uuid

from llm.providers.manager import ProviderManager
from rag.chunking.recursive_chunker import RecursiveCharacterChunker
from rag.documents.models import Document
from rag.embeddings.mock_embeddings import MockEmbeddingModel
from rag.indexing.pipeline import RAGIndexingPipeline
from rag.pipeline.pipeline import RAGPipeline
from rag.retrieval.models import RetrievalStrategy
from rag.retrieval.service import RetrievalService
from rag.vector_store.memory_store import InMemoryVectorStore

from .datasets import BenchmarkCase, BenchmarkCaseType, EvaluationDataset
from .metrics import (
    answer_relevance_score,
    citation_coverage_score,
    evidence_grounding_score,
    evidence_relevance_score,
    factual_correctness_score,
    hallucination_rate,
    list_item_coverage_score,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    retrieval_precision,
    retrieval_recall,
)


class EvaluationError(Exception):
    """Base error for evaluation engine failures."""


class EvaluationProviderError(EvaluationError):
    """Raised when a requested live LLM provider is unavailable or fails."""


class ExecutionMode(str, enum.Enum):
    """Explicitly distinguishes mock, simulated, and genuine live-provider evaluations."""
    MOCK = "mock"
    SIMULATED = "simulated"
    LIVE_PROVIDER = "live_provider"


@dataclass
class EvaluationThresholds:
    """Configurable pass/fail quality gates for an evaluation run."""
    min_precision_at_k: float = 0.25
    min_recall_at_k: float = 0.50
    min_mrr: float = 0.50
    min_ndcg_at_k: float = 0.50
    min_factual_correctness: float = 0.25
    min_evidence_grounding: float = 0.30
    max_hallucination_rate: float = 0.50

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class EvaluationConfig:
    """Configuration for a reproducible benchmark evaluation run."""
    dataset_id: str = "autoops-benchmark-v1"
    strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    top_k: int = 3
    execution_mode: ExecutionMode = ExecutionMode.MOCK
    provider: str = "mock"
    model: Optional[str] = None
    embedding_seed: int = 42
    thresholds: EvaluationThresholds = field(default_factory=EvaluationThresholds)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "strategy": self.strategy.value if isinstance(self.strategy, RetrievalStrategy) else str(self.strategy),
            "top_k": self.top_k,
            "execution_mode": self.execution_mode.value,
            "provider": self.provider,
            "model": self.model,
            "embedding_seed": self.embedding_seed,
            "thresholds": self.thresholds.to_dict(),
        }


@dataclass
class CaseEvaluationResult:
    """Per-query retrieval and answer quality evaluation metrics."""
    case_id: str
    case_type: str
    task_type: str
    query: str
    retrieved_doc_ids: List[str]
    retrieval_precision: float
    retrieval_recall: float
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    evidence_relevance: float
    answer_relevance: float
    factual_correctness: float
    evidence_grounding: float
    citation_coverage: float
    hallucination_rate: float
    hypothesis_quality: float
    recommendation_relevance: float
    evidence_sufficiency: str
    answer_preview: str
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AggregateEvaluationMetrics:
    """Aggregate metrics computed across all evaluated benchmark cases."""
    total_cases: int
    evaluated_cases: int
    failed_cases: int
    mean_precision: float
    mean_recall: float
    mean_precision_at_k: float
    mean_recall_at_k: float
    mrr: float
    mean_ndcg_at_k: float
    mean_evidence_relevance: float
    mean_answer_relevance: float
    mean_factual_correctness: float
    mean_evidence_grounding: float
    mean_citation_coverage: float
    mean_hallucination_rate: float
    mean_hypothesis_quality: float
    mean_recommendation_relevance: float
    negative_rejection_rate: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationReport:
    """Complete structured evaluation run report."""
    run_id: str
    dataset_id: str
    dataset_version: str
    execution_mode: str
    is_simulated: bool
    provider_name: str
    model_name: str
    timestamp: str
    duration_seconds: float
    config: Dict[str, Any]
    aggregate_metrics: AggregateEvaluationMetrics
    per_case_results: List[CaseEvaluationResult]
    passed: bool
    threshold_failures: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "execution_mode": self.execution_mode,
            "is_simulated": self.is_simulated,
            "provider_name": self.provider_name,
            "model_name": self.model_name,
            "timestamp": self.timestamp,
            "duration_seconds": self.duration_seconds,
            "config": self.config,
            "aggregate_metrics": self.aggregate_metrics.to_dict(),
            "per_case_results": [c.to_dict() for c in self.per_case_results],
            "passed": self.passed,
            "threshold_failures": self.threshold_failures,
        }


def _mean(values: List[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


class EvaluationEngine:
    """
    Executes reproducible RAG retrieval and LLM answer quality benchmarks
    using AutoOps's existing indexing, retrieval, and pipeline components.
    """

    def run_evaluation(
        self,
        dataset: EvaluationDataset,
        config: Optional[EvaluationConfig] = None,
        provider_manager: Optional[ProviderManager] = None,
    ) -> EvaluationReport:
        cfg = config or EvaluationConfig()
        if cfg.top_k <= 0:
            raise EvaluationError("EvaluationConfig.top_k must be a positive integer.")

        dataset.validate()
        start_time = time.time()

        # Verify live provider availability explicitly (never silently fall back to mock)
        if cfg.execution_mode == ExecutionMode.LIVE_PROVIDER:
            if provider_manager is None:
                raise EvaluationProviderError(
                    "LIVE_PROVIDER mode requires an initialized ProviderManager."
                )
            if not cfg.provider or cfg.provider == "mock":
                raise EvaluationProviderError(
                    "LIVE_PROVIDER mode cannot use 'mock' as the provider."
                )
            try:
                provider_obj = provider_manager.get_provider(cfg.provider)
                if not provider_obj.check_availability():
                    raise EvaluationProviderError(
                        f"Live provider '{cfg.provider}' is not available or not authenticated."
                    )
            except Exception as exc:
                if isinstance(exc, EvaluationProviderError):
                    raise
                raise EvaluationProviderError(
                    f"Live provider '{cfg.provider}' initialization failed: {exc}"
                ) from exc

        # Build isolated, reproducible in-memory RAG index for the benchmark corpus
        chunker = RecursiveCharacterChunker(chunk_size=300, chunk_overlap=40)
        embedding_model = MockEmbeddingModel(dimension=64, seed=cfg.embedding_seed)
        vector_store = InMemoryVectorStore(dimension=64)
        indexer = RAGIndexingPipeline(
            chunker=chunker,
            embedding_model=embedding_model,
            vector_store=vector_store,
        )

        rag_docs = [
            Document.create(
                source_path=d.source_path,
                extracted_text=d.content,
                file_type=d.doc_type,
                document_id=d.doc_id,
            )
            for d in dataset.documents
        ]
        indexer.index_documents(rag_docs)

        retrieval_service = RetrievalService(
            vector_store=vector_store,
            embedding_model=embedding_model,
            default_strategy=cfg.strategy,
            default_top_k=cfg.top_k,
        )
        rag_pipeline = RAGPipeline(
            retrieval_service=retrieval_service,
            provider_manager=provider_manager if cfg.execution_mode == ExecutionMode.LIVE_PROVIDER else None,
            default_provider="mock" if cfg.execution_mode != ExecutionMode.LIVE_PROVIDER else cfg.provider,
        )

        per_case: List[CaseEvaluationResult] = []
        used_provider = cfg.provider
        used_model = cfg.model or "autoops-mock-rag-v1"
        is_simulated = cfg.execution_mode != ExecutionMode.LIVE_PROVIDER

        for case in dataset.cases:
            case_res = self._evaluate_case(
                case=case,
                rag_pipeline=rag_pipeline,
                cfg=cfg,
            )
            per_case.append(case_res)

        aggregate = self._compute_aggregate(dataset.cases, per_case)
        failures = self._check_thresholds(aggregate, cfg.thresholds)
        duration = round(time.time() - start_time, 4)

        return EvaluationReport(
            run_id=f"eval_{uuid.uuid4().hex[:12]}",
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            execution_mode=cfg.execution_mode.value,
            is_simulated=is_simulated,
            provider_name=used_provider,
            model_name=used_model,
            timestamp=datetime.now(timezone.utc).isoformat(),
            duration_seconds=duration,
            config=cfg.to_dict(),
            aggregate_metrics=aggregate,
            per_case_results=per_case,
            passed=len(failures) == 0,
            threshold_failures=failures,
        )

    def _evaluate_case(
        self,
        case: BenchmarkCase,
        rag_pipeline: RAGPipeline,
        cfg: EvaluationConfig,
    ) -> CaseEvaluationResult:
        try:
            # For insufficient_evidence cases, apply a strict min_score if not overridden
            min_score = 0.65 if case.case_type in (
                BenchmarkCaseType.NEGATIVE,
                BenchmarkCaseType.INSUFFICIENT_EVIDENCE,
            ) else None

            rag_resp = rag_pipeline.query(
                query=case.query,
                task_type=case.task_type,
                strategy=cfg.strategy,
                top_k=cfg.top_k,
                min_score=min_score,
                provider=cfg.provider if cfg.execution_mode == ExecutionMode.LIVE_PROVIDER else None,
                model=cfg.model,
            )

            # Strict live-provider guard: never accept simulated fallback when LIVE_PROVIDER requested
            if cfg.execution_mode == ExecutionMode.LIVE_PROVIDER and rag_resp.is_simulated:
                raise EvaluationProviderError(
                    f"Live provider '{cfg.provider}' fell back to simulation during case '{case.case_id}'."
                )

            retrieved_ids = [ev.document_id for ev in rag_resp.evidence]
            evidence_texts = [ev.text for ev in rag_resp.evidence]
            evidence_scores = [float(ev.score) for ev in rag_resp.evidence]

            r_prec = retrieval_precision(retrieved_ids, case.relevant_doc_ids)
            r_rec = retrieval_recall(retrieved_ids, case.relevant_doc_ids)
            p_at_k = precision_at_k(retrieved_ids, case.relevant_doc_ids, cfg.top_k)
            rec_at_k = recall_at_k(retrieved_ids, case.relevant_doc_ids, cfg.top_k)
            mrr_val = reciprocal_rank(retrieved_ids, case.relevant_doc_ids)
            ndcg_val = ndcg_at_k(retrieved_ids, case.relevance_grades, cfg.top_k)
            ev_rel = evidence_relevance_score(evidence_scores)

            ans_rel = answer_relevance_score(case.query, rag_resp.answer)
            fact_corr = factual_correctness_score(
                rag_resp.answer,
                case.reference_answer,
                case.expected_key_facts,
            )
            ev_ground = evidence_grounding_score(rag_resp.answer, evidence_texts)
            cit_cov = citation_coverage_score(rag_resp.sources, case.expected_sources)
            hal_rate = hallucination_rate(
                rag_resp.answer,
                evidence_texts,
                case.forbidden_claims,
            )
            hyp_qual = list_item_coverage_score(rag_resp.hypotheses, case.expected_root_causes)
            rec_rel = list_item_coverage_score(
                rag_resp.recommended_actions,
                case.expected_recommendations,
            )

            return CaseEvaluationResult(
                case_id=case.case_id,
                case_type=case.case_type.value,
                task_type=case.task_type,
                query=case.query,
                retrieved_doc_ids=retrieved_ids,
                retrieval_precision=round(r_prec, 4),
                retrieval_recall=round(r_rec, 4),
                precision_at_k=round(p_at_k, 4),
                recall_at_k=round(rec_at_k, 4),
                reciprocal_rank=round(mrr_val, 4),
                ndcg_at_k=round(ndcg_val, 4),
                evidence_relevance=round(ev_rel, 4),
                answer_relevance=round(ans_rel, 4),
                factual_correctness=round(fact_corr, 4),
                evidence_grounding=round(ev_ground, 4),
                citation_coverage=round(cit_cov, 4),
                hallucination_rate=round(hal_rate, 4),
                hypothesis_quality=round(hyp_qual, 4),
                recommendation_relevance=round(rec_rel, 4),
                evidence_sufficiency=rag_resp.evidence_sufficiency,
                answer_preview=rag_resp.answer[:300],
            )
        except EvaluationProviderError:
            raise
        except Exception as exc:
            return CaseEvaluationResult(
                case_id=case.case_id,
                case_type=case.case_type.value,
                task_type=case.task_type,
                query=case.query,
                retrieved_doc_ids=[],
                retrieval_precision=0.0,
                retrieval_recall=0.0,
                precision_at_k=0.0,
                recall_at_k=0.0,
                reciprocal_rank=0.0,
                ndcg_at_k=0.0,
                evidence_relevance=0.0,
                answer_relevance=0.0,
                factual_correctness=0.0,
                evidence_grounding=0.0,
                citation_coverage=0.0,
                hallucination_rate=1.0,
                hypothesis_quality=0.0,
                recommendation_relevance=0.0,
                evidence_sufficiency="error",
                answer_preview="",
                error=str(exc),
            )

    def _compute_aggregate(
        self,
        cases: List[BenchmarkCase],
        results: List[CaseEvaluationResult],
    ) -> AggregateEvaluationMetrics:
        ok = [r for r in results if r.error is None]
        failed_count = len(results) - len(ok)

        # Retrieval ranking metrics are computed over cases that have expected relevant docs
        retrieval_cases = [
            r for r, c in zip(results, cases) if r.error is None and len(c.relevant_doc_ids) > 0
        ]
        neg_cases = [
            r for r, c in zip(results, cases)
            if r.error is None and c.case_type in (BenchmarkCaseType.NEGATIVE, BenchmarkCaseType.INSUFFICIENT_EVIDENCE)
        ]
        neg_rejected = sum(
            1 for r in neg_cases
            if r.evidence_sufficiency == "insufficient" or r.hallucination_rate == 0.0
        )

        return AggregateEvaluationMetrics(
            total_cases=len(results),
            evaluated_cases=len(ok),
            failed_cases=failed_count,
            mean_precision=_mean([r.retrieval_precision for r in retrieval_cases]),
            mean_recall=_mean([r.retrieval_recall for r in retrieval_cases]),
            mean_precision_at_k=_mean([r.precision_at_k for r in retrieval_cases]),
            mean_recall_at_k=_mean([r.recall_at_k for r in retrieval_cases]),
            mrr=round(mean_reciprocal_rank([r.reciprocal_rank for r in retrieval_cases]), 4),
            mean_ndcg_at_k=_mean([r.ndcg_at_k for r in retrieval_cases]),
            mean_evidence_relevance=_mean([r.evidence_relevance for r in retrieval_cases]),
            mean_answer_relevance=_mean([r.answer_relevance for r in ok]),
            mean_factual_correctness=_mean([r.factual_correctness for r in ok]),
            mean_evidence_grounding=_mean([r.evidence_grounding for r in retrieval_cases]),
            mean_citation_coverage=_mean([r.citation_coverage for r in retrieval_cases]),
            mean_hallucination_rate=_mean([r.hallucination_rate for r in ok]),
            mean_hypothesis_quality=_mean([r.hypothesis_quality for r in retrieval_cases]),
            mean_recommendation_relevance=_mean([r.recommendation_relevance for r in retrieval_cases]),
            negative_rejection_rate=round(neg_rejected / len(neg_cases), 4) if neg_cases else 1.0,
        )

    @staticmethod
    def _check_thresholds(
        agg: AggregateEvaluationMetrics,
        t: EvaluationThresholds,
    ) -> List[str]:
        failures: List[str] = []
        if agg.failed_cases > 0:
            failures.append(f"{agg.failed_cases} case(s) failed during evaluation.")
        if agg.mean_precision_at_k < t.min_precision_at_k:
            failures.append(f"precision_at_k {agg.mean_precision_at_k} < {t.min_precision_at_k}")
        if agg.mean_recall_at_k < t.min_recall_at_k:
            failures.append(f"recall_at_k {agg.mean_recall_at_k} < {t.min_recall_at_k}")
        if agg.mrr < t.min_mrr:
            failures.append(f"mrr {agg.mrr} < {t.min_mrr}")
        if agg.mean_ndcg_at_k < t.min_ndcg_at_k:
            failures.append(f"ndcg_at_k {agg.mean_ndcg_at_k} < {t.min_ndcg_at_k}")
        if agg.mean_factual_correctness < t.min_factual_correctness:
            failures.append(
                f"factual_correctness {agg.mean_factual_correctness} < {t.min_factual_correctness}"
            )
        if agg.mean_evidence_grounding < t.min_evidence_grounding:
            failures.append(
                f"evidence_grounding {agg.mean_evidence_grounding} < {t.min_evidence_grounding}"
            )
        if agg.mean_hallucination_rate > t.max_hallucination_rate:
            failures.append(
                f"hallucination_rate {agg.mean_hallucination_rate} > {t.max_hallucination_rate}"
            )
        return failures


def compare_evaluation_runs(
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
) -> Dict[str, Any]:
    """Compares aggregate metrics between a baseline and candidate evaluation report."""
    b_metrics = baseline.get("aggregate_metrics", {})
    c_metrics = candidate.get("aggregate_metrics", {})

    higher_is_better = [
        "mean_precision_at_k",
        "mean_recall_at_k",
        "mrr",
        "mean_ndcg_at_k",
        "mean_factual_correctness",
        "mean_evidence_grounding",
        "mean_citation_coverage",
        "negative_rejection_rate",
    ]
    lower_is_better = ["mean_hallucination_rate"]

    deltas: Dict[str, float] = {}
    improved: List[str] = []
    regressed: List[str] = []

    for key in higher_is_better:
        diff = round(float(c_metrics.get(key, 0.0)) - float(b_metrics.get(key, 0.0)), 4)
        deltas[key] = diff
        if diff > 0:
            improved.append(key)
        elif diff < 0:
            regressed.append(key)

    for key in lower_is_better:
        diff = round(float(c_metrics.get(key, 0.0)) - float(b_metrics.get(key, 0.0)), 4)
        deltas[key] = diff
        if diff < 0:
            improved.append(key)
        elif diff > 0:
            regressed.append(key)

    return {
        "baseline_run_id": baseline.get("run_id"),
        "candidate_run_id": candidate.get("run_id"),
        "metric_deltas": deltas,
        "improved_metrics": improved,
        "regressed_metrics": regressed,
    }
