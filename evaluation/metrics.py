"""metrics.py - Deterministic RAG Retrieval & LLM Answer Quality Metrics.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.1)

Provides mathematically exact, reproducible metrics for:
- Retrieval Precision, Recall, Precision@K, Recall@K, MRR, NDCG@K, Evidence Relevance
- Answer Relevance, Factual Correctness, Evidence Grounding, Citation Coverage,
  Hallucination Rate, Hypothesis Quality, Recommendation Relevance, and
  Insufficient-Evidence Compliance.
"""

import math
import re
from typing import Dict, Iterable, List, Sequence, Set


_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "has", "have", "how", "in", "is", "it", "its", "of", "on",
    "or", "that", "the", "this", "these", "those", "to", "was", "were",
    "what", "when", "where", "which", "who", "whom", "whose", "why", "will",
    "with",
}


def _tokenize(text: str) -> List[str]:
    if not text:
        return []
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


# ============================================================================
# 1. RAG Retrieval Metrics
# ============================================================================

def retrieval_precision(retrieved_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    """Fraction of unique retrieved documents that are relevant."""
    unique_ret = _dedupe_preserve_order(retrieved_ids)
    if not unique_ret:
        return 0.0
    hits = sum(1 for doc_id in unique_ret if doc_id in relevant_ids)
    return hits / len(unique_ret)


def retrieval_recall(retrieved_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    """Fraction of relevant documents that were retrieved (0.0 if relevant_ids is empty)."""
    if not relevant_ids:
        return 0.0
    unique_ret = set(retrieved_ids)
    hits = sum(1 for doc_id in relevant_ids if doc_id in unique_ret)
    return hits / len(relevant_ids)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Precision over the top-K unique retrieved documents."""
    if k <= 0:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(top_k)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Recall over the top-K unique retrieved documents."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = set(_dedupe_preserve_order(retrieved_ids)[:k])
    hits = sum(1 for doc_id in relevant_ids if doc_id in top_k)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    """1 / rank (1-indexed) of the first relevant document, or 0.0 if none found."""
    if not relevant_ids:
        return 0.0
    for idx, doc_id in enumerate(_dedupe_preserve_order(retrieved_ids), start=1):
        if doc_id in relevant_ids:
            return 1.0 / idx
    return 0.0


def mean_reciprocal_rank(per_query_ranks: Sequence[float]) -> float:
    """Mean of reciprocal ranks across queries."""
    if not per_query_ranks:
        return 0.0
    return sum(per_query_ranks) / len(per_query_ranks)


def dcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_grades: Dict[str, float],
    k: int,
) -> float:
    """Discounted Cumulative Gain at K using exponential gain (2^rel - 1) / log2(rank + 1)."""
    if k <= 0:
        return 0.0
    dcg = 0.0
    for idx, doc_id in enumerate(_dedupe_preserve_order(retrieved_ids)[:k], start=1):
        rel = max(0.0, float(relevance_grades.get(doc_id, 0.0)))
        if rel > 0.0:
            dcg += (math.pow(2.0, rel) - 1.0) / math.log2(idx + 1)
    return dcg


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_grades: Dict[str, float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at K (0.0 if ideal DCG is 0)."""
    if k <= 0 or not relevance_grades:
        return 0.0
    ideal_order = sorted(
        relevance_grades.keys(),
        key=lambda d: relevance_grades[d],
        reverse=True,
    )
    idcg = dcg_at_k(ideal_order, relevance_grades, k)
    if idcg <= 0.0:
        return 0.0
    actual_dcg = dcg_at_k(retrieved_ids, relevance_grades, k)
    return min(1.0, actual_dcg / idcg)


def evidence_relevance_score(scores: Sequence[float]) -> float:
    """Average retrieval score across returned evidence chunks."""
    if not scores:
        return 0.0
    return max(0.0, min(1.0, sum(scores) / len(scores)))


# ============================================================================
# 2. LLM Answer Quality & Grounding Metrics
# ============================================================================

def answer_relevance_score(query: str, answer: str) -> float:
    """Measures how well the answer addresses key terms in the query (0.0 to 1.0)."""
    q_tokens = set(_tokenize(query))
    a_tokens = set(_tokenize(answer))
    if not q_tokens or not a_tokens:
        return 0.0
    overlap = len(q_tokens & a_tokens)
    return min(1.0, overlap / len(q_tokens))


def factual_correctness_score(
    answer: str,
    reference_answer: str,
    expected_key_facts: Sequence[str] = (),
) -> float:
    """
    Reference-based factual correctness combining:
    - Key-fact phrase/token coverage (weight 0.65 when key facts provided)
    - Token F1 similarity against the reference answer (weight 0.35)
    """
    a_tokens = set(_tokenize(answer))
    r_tokens = set(_tokenize(reference_answer))
    if not a_tokens or not r_tokens:
        return 0.0

    prec = len(a_tokens & r_tokens) / len(a_tokens)
    rec = len(a_tokens & r_tokens) / len(r_tokens)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    if not expected_key_facts:
        return min(1.0, f1)

    answer_lower = answer.lower()
    fact_hits = 0.0
    for fact in expected_key_facts:
        f_tokens = set(_tokenize(fact))
        if fact.lower() in answer_lower:
            fact_hits += 1.0
        elif f_tokens:
            fact_hits += len(f_tokens & a_tokens) / len(f_tokens)
    fact_score = fact_hits / len(expected_key_facts)

    return min(1.0, 0.65 * fact_score + 0.35 * f1)


def evidence_grounding_score(answer: str, evidence_texts: Sequence[str]) -> float:
    """
    Measures the fraction of contentful answer sentences whose key terms
    are grounded in the retrieved evidence texts.
    """
    if not answer or not evidence_texts:
        return 0.0
    evidence_tokens = set(_tokenize(" ".join(evidence_texts)))
    if not evidence_tokens:
        return 0.0

    sentences = [s.strip() for s in re.split(r"[.\n]+", answer) if len(s.strip()) > 12]
    if not sentences:
        return 0.0

    grounded_total = 0.0
    for sent in sentences:
        s_tokens = set(_tokenize(sent))
        if not s_tokens:
            continue
        overlap_ratio = len(s_tokens & evidence_tokens) / len(s_tokens)
        grounded_total += min(1.0, overlap_ratio * 2.0)  # >=50% token grounding counts as supported
    return min(1.0, grounded_total / len(sentences))


def citation_coverage_score(
    cited_sources: Sequence[str],
    expected_sources: Sequence[str],
) -> float:
    """Fraction of expected source files/documents present in cited sources."""
    if not expected_sources:
        return 1.0 if not cited_sources else 1.0
    cited_norm = {s.replace("\\", "/").split("/")[-1].lower() for s in cited_sources}
    hits = 0
    for exp in expected_sources:
        exp_name = exp.replace("\\", "/").split("/")[-1].lower()
        if any(exp_name in c for c in cited_norm):
            hits += 1
    return hits / len(expected_sources)


def hallucination_rate(
    answer: str,
    evidence_texts: Sequence[str],
    forbidden_claims: Sequence[str] = (),
) -> float:
    """
    Estimates unsupported/hallucinated content rate (0.0 = clean, 1.0 = fully hallucinated).
    Penalizes explicit forbidden/fabricated claims and ungrounded factual assertions.
    """
    if not answer or not answer.strip():
        return 0.0
    answer_lower = answer.lower()

    # Check explicit forbidden claims (e.g. fabricated endpoints or unrelated systems)
    forbidden_hits = sum(1 for fc in forbidden_claims if fc.lower() in answer_lower)
    if forbidden_claims and forbidden_hits > 0:
        return min(1.0, 0.5 + 0.5 * (forbidden_hits / len(forbidden_claims)))

    if not evidence_texts:
        # If there is no evidence, an answer that admits insufficiency has 0 hallucination
        insufficiency_markers = (
            "insufficient",
            "no matching",
            "not found",
            "unavailable",
            "cannot determine",
            "no evidence",
        )
        if any(m in answer_lower for m in insufficiency_markers):
            return 0.0
        return 1.0

    grounding = evidence_grounding_score(answer, evidence_texts)
    return max(0.0, min(1.0, 1.0 - grounding))


def list_item_coverage_score(
    produced_items: Sequence[str],
    expected_items: Sequence[str],
) -> float:
    """Measures token-level coverage of expected hypotheses or recommendations."""
    if not expected_items:
        return 1.0
    if not produced_items:
        return 0.0
    combined_tokens = set(_tokenize(" ".join(produced_items)))
    combined_lower = " ".join(produced_items).lower()
    total = 0.0
    for exp in expected_items:
        if exp.lower() in combined_lower:
            total += 1.0
        else:
            exp_tokens = set(_tokenize(exp))
            if exp_tokens:
                total += len(exp_tokens & combined_tokens) / len(exp_tokens)
    return min(1.0, total / len(expected_items))
