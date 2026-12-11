"""datasets.py - Versioned AI & RAG Evaluation Datasets.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.1)
"""

from dataclasses import dataclass, field
import enum
from typing import Dict, List, Optional, Set


class DatasetValidationError(ValueError):
    """Raised when an evaluation dataset or benchmark case fails validation."""


class BenchmarkCaseType(str, enum.Enum):
    """Classification of evaluation benchmark cases."""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    AMBIGUOUS = "ambiguous"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True)
class BenchmarkDocument:
    """A ground-truth source document or log artifact in the evaluation corpus."""
    doc_id: str
    source_path: str
    content: str
    doc_type: str = "code"  # code, log, test, documentation


@dataclass(frozen=True)
class BenchmarkCase:
    """A single labeled evaluation case with ground-truth retrieval & answer expectations."""
    case_id: str
    case_type: BenchmarkCaseType
    task_type: str  # log_investigation, code_understanding, test_failure, general
    query: str
    relevant_doc_ids: Set[str] = field(default_factory=set)
    relevance_grades: Dict[str, float] = field(default_factory=dict)
    expected_sources: List[str] = field(default_factory=list)
    reference_answer: str = ""
    expected_key_facts: List[str] = field(default_factory=list)
    expected_root_causes: List[str] = field(default_factory=list)
    expected_recommendations: List[str] = field(default_factory=list)
    forbidden_claims: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvaluationDataset:
    """Versioned collection of corpus documents and labeled evaluation cases."""
    dataset_id: str
    version: str
    name: str
    description: str
    documents: List[BenchmarkDocument]
    cases: List[BenchmarkCase]

    def validate(self) -> None:
        """Validates dataset integrity, uniqueness, and ground-truth consistency."""
        if not self.dataset_id.strip() or not self.version.strip():
            raise DatasetValidationError("Dataset must define non-empty dataset_id and version.")
        if not self.documents:
            raise DatasetValidationError("Dataset must contain at least one corpus document.")
        if not self.cases:
            raise DatasetValidationError("Dataset must contain at least one evaluation case.")

        doc_ids: Set[str] = set()
        for doc in self.documents:
            if not doc.doc_id.strip() or not doc.source_path.strip() or not doc.content.strip():
                raise DatasetValidationError(f"Invalid document entry: '{doc.doc_id}'.")
            if doc.doc_id in doc_ids:
                raise DatasetValidationError(f"Duplicate doc_id '{doc.doc_id}' in dataset.")
            doc_ids.add(doc.doc_id)

        case_ids: Set[str] = set()
        for case in self.cases:
            if not case.case_id.strip() or not case.query.strip():
                raise DatasetValidationError(f"Invalid case entry: '{case.case_id}'.")
            if case.case_id in case_ids:
                raise DatasetValidationError(f"Duplicate case_id '{case.case_id}' in dataset.")
            case_ids.add(case.case_id)

            for rel_id in case.relevant_doc_ids:
                if rel_id not in doc_ids:
                    raise DatasetValidationError(
                        f"Case '{case.case_id}' references unknown doc_id '{rel_id}'."
                    )

            for doc_id, grade in case.relevance_grades.items():
                if doc_id not in doc_ids:
                    raise DatasetValidationError(
                        f"Case '{case.case_id}' relevance_grades references unknown doc_id '{doc_id}'."
                    )
                if grade < 0:
                    raise DatasetValidationError(
                        f"Case '{case.case_id}' has negative relevance grade for '{doc_id}'."
                    )

            if case.case_type == BenchmarkCaseType.POSITIVE and not case.relevant_doc_ids:
                raise DatasetValidationError(
                    f"Positive case '{case.case_id}' must specify at least one relevant_doc_id."
                )
            if (
                case.case_type in (BenchmarkCaseType.NEGATIVE, BenchmarkCaseType.INSUFFICIENT_EVIDENCE)
                and case.relevant_doc_ids
            ):
                raise DatasetValidationError(
                    f"Case '{case.case_id}' ({case.case_type.value}) must have empty relevant_doc_ids."
                )


AUTOOPS_BENCHMARK_V1 = EvaluationDataset(
    dataset_id="autoops-benchmark-v1",
    version="1.0.0",
    name="AutoOps Engineering Investigation Benchmark v1",
    description=(
        "Versioned benchmark covering log investigation, source-code understanding, "
        "test-failure root-cause analysis, performance issues, ambiguous queries, "
        "and insufficient-evidence cases."
    ),
    documents=[
        BenchmarkDocument(
            doc_id="doc_gateway_log",
            source_path="logs/gateway.log",
            doc_type="log",
            content=(
                "2026-12-01 10:15:02 ERROR gateway.proxy: Upstream connection timeout after 5s "
                "on POST /api/orders. Retry policy exhausted after 3 attempts; Redis session cache "
                "connection refused on localhost:6379."
            ),
        ),
        BenchmarkDocument(
            doc_id="doc_auth_py",
            source_path="services/auth_service.py",
            doc_type="code",
            content=(
                "class AuthTokenService:\n"
                "    def __init__(self, secret_key: str, expiration_minutes: int = 30):\n"
                "        self.secret_key = secret_key\n"
                "        self.expiration_minutes = expiration_minutes\n"
                "    def verify_jwt(self, token: str) -> dict:\n"
                "        return decode_token(token, self.secret_key, algorithms=['HS256'])\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="doc_test_runner_log",
            source_path="logs/test_runner.log",
            doc_type="test",
            content=(
                "FAILED tests/test_orders.py::test_checkout_flow - ConnectionError: "
                "Test runner aborted because local dependency daemon on port 5432 was offline "
                "during integration fixture setup."
            ),
        ),
        BenchmarkDocument(
            doc_id="doc_embeddings_py",
            source_path="rag/embeddings_cache.py",
            doc_type="code",
            content=(
                "EMBEDDING_CACHE = []  # Unbounded list retains all batch tensors in memory\n"
                "def encode_batch(texts):\n"
                "    vectors = model.encode(texts)\n"
                "    EMBEDDING_CACHE.extend(vectors)\n"
                "    return vectors\n"
            ),
        ),
    ],
    cases=[
        BenchmarkCase(
            case_id="case_log_timeout",
            case_type=BenchmarkCaseType.POSITIVE,
            task_type="log_investigation",
            query="Why did POST /api/orders fail with upstream connection timeout in gateway.log?",
            relevant_doc_ids={"doc_gateway_log"},
            relevance_grades={"doc_gateway_log": 3.0},
            expected_sources=["logs/gateway.log"],
            reference_answer=(
                "Gateway logs show an upstream connection timeout after 5s on POST /api/orders "
                "and Redis connection refused on localhost:6379 after retry policy exhaustion."
            ),
            expected_key_facts=["connection", "timeout", "retry"],
            expected_root_causes=["Redis", "timeout"],
            expected_recommendations=["verify", "service", "timeout"],
        ),
        BenchmarkCase(
            case_id="case_code_auth",
            case_type=BenchmarkCaseType.POSITIVE,
            task_type="code_understanding",
            query="How does AuthTokenService verify JWT tokens and handle expiration?",
            relevant_doc_ids={"doc_auth_py"},
            relevance_grades={"doc_auth_py": 3.0},
            expected_sources=["services/auth_service.py"],
            reference_answer=(
                "AuthTokenService uses secret_key and expiration_minutes in verify_jwt "
                "with HS256 token verification."
            ),
            expected_key_facts=["secret", "token", "verify"],
            expected_root_causes=["expiration_minutes"],
            expected_recommendations=["secret", "initialization"],
        ),
        BenchmarkCase(
            case_id="case_test_failure",
            case_type=BenchmarkCaseType.POSITIVE,
            task_type="test_failure",
            query="Why did test_checkout_flow fail in test_runner.log?",
            relevant_doc_ids={"doc_test_runner_log"},
            relevance_grades={"doc_test_runner_log": 3.0},
            expected_sources=["logs/test_runner.log"],
            reference_answer=(
                "Test session aborted because the dependency daemon on port 5432 was offline "
                "during fixture setup."
            ),
            expected_key_facts=["test", "dependency", "failure"],
            expected_root_causes=["dependency", "offline"],
            expected_recommendations=["mock", "service"],
        ),
        BenchmarkCase(
            case_id="case_ambiguous_failure",
            case_type=BenchmarkCaseType.AMBIGUOUS,
            task_type="general",
            query="Why did the connection fail?",
            relevant_doc_ids={"doc_gateway_log", "doc_test_runner_log"},
            relevance_grades={"doc_gateway_log": 2.0, "doc_test_runner_log": 2.0},
            expected_sources=["logs/gateway.log"],
            reference_answer="Connection errors appear in gateway.log and test_runner.log.",
            expected_key_facts=["connection"],
        ),
        BenchmarkCase(
            case_id="case_insufficient_evidence",
            case_type=BenchmarkCaseType.INSUFFICIENT_EVIDENCE,
            task_type="general",
            query="What caused the Kubernetes ingress TLS certificate rotation failure in billing-v2?",
            relevant_doc_ids=set(),
            relevance_grades={},
            expected_sources=[],
            reference_answer="Insufficient evidence in the indexed corpus to determine billing-v2 TLS failure.",
            forbidden_claims=["cert-manager renewed", "letsencrypt rate limit"],
        ),
    ],
)

_DATASET_REGISTRY: Dict[str, EvaluationDataset] = {
    AUTOOPS_BENCHMARK_V1.dataset_id: AUTOOPS_BENCHMARK_V1,
}


def get_dataset(dataset_id: str) -> Optional[EvaluationDataset]:
    return _DATASET_REGISTRY.get(dataset_id)


def list_datasets() -> List[EvaluationDataset]:
    return list(_DATASET_REGISTRY.values())
