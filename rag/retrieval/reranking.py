"""reranking.py - Modular Candidate Reranking Layer.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.3)

Provides:
- BaseReranker: Abstract interface for post-retrieval candidate reordering.
- LexicalContextReranker: Lightweight, dependency-free local reranker combining
  term coverage, phrase alignment, structural header proximity, and retrieval scores.
- CrossEncoderReranker: Adapter for neural cross-encoder models with graceful
  OptionalDependencyError handling.
- RerankingError: Domain exception for reranking failures.
"""

from typing import List, Optional, Any, Dict
from abc import ABC, abstractmethod
import re

from rag.retrieval.models import RetrievalResult
from rag.retrieval.keyword import tokenize_technical_text, ENGLISH_STOPWORDS
from rag.loaders.base import OptionalDependencyError


class RerankingError(Exception):
    """Base exception for reranking errors."""
    pass


class BaseReranker(ABC):
    """
    Abstract base interface for candidate rerankers.
    
    Contracts:
    1. Must preserve original candidate scores (semantic_score, keyword_score, fusion_score).
    2. Must populate `rerank_score` distinctly from the initial retrieval `score`.
    3. Must update `rank` (1-indexed) based on the new reranking order.
    """

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        Reranks a list of candidate RetrievalResult objects for the given query.
        """
        pass


class LexicalContextReranker(BaseReranker):
    """
    Lightweight, deterministic local reranker.
    
    Scores candidates using a combination of:
    - Query term coverage ratio (% of distinct non-stopwords present in candidate).
    - Exact query phrase substring match bonus.
    - First-line / structural header match bonus (e.g. class, def, error headers).
    - Scaled initial retrieval score preservation.
    """

    def __init__(
        self,
        retrieval_weight: float = 0.4,
        term_coverage_weight: float = 0.35,
        exact_phrase_bonus: float = 0.15,
        header_bonus: float = 0.10,
    ) -> None:
        self.retrieval_weight = retrieval_weight
        self.term_coverage_weight = term_coverage_weight
        self.exact_phrase_bonus = exact_phrase_bonus
        self.header_bonus = header_bonus

    def rerank(
        self,
        query: str,
        candidates: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """Reranks candidates based on lexical and structural contextual signals."""
        if not candidates:
            return []

        clean_query = query.strip()
        if not clean_query:
            return candidates[:top_k] if top_k else candidates

        query_lower = clean_query.lower()
        query_terms = set(
            t for t in tokenize_technical_text(query_lower)
            if t not in ENGLISH_STOPWORDS or len(t) > 3
        )
        if not query_terms:
            query_terms = set(tokenize_technical_text(query_lower))

        max_orig_score = max(abs(c.score) for c in candidates) if candidates else 1.0
        if max_orig_score <= 1e-12:
            max_orig_score = 1.0

        reranked_items: List[RetrievalResult] = []

        for cand in candidates:
            cand_text_lower = cand.text.lower()
            cand_tokens = set(tokenize_technical_text(cand_text_lower))

            # 1. Term coverage: fraction of query terms present in candidate
            if query_terms:
                matched_terms = query_terms.intersection(cand_tokens)
                coverage = len(matched_terms) / len(query_terms)
            else:
                coverage = 0.0

            # 2. Exact phrase bonus
            exact_match = 1.0 if query_lower in cand_text_lower else 0.0

            # 3. Structural header bonus (matches in first non-empty line)
            first_line = ""
            for line in cand.text.splitlines():
                if line.strip():
                    first_line = line.strip().lower()
                    break
            header_match = 1.0 if any(t in first_line for t in query_terms) else 0.0

            # 4. Normalized initial retrieval score
            norm_retrieval = min(1.0, max(0.0, cand.score / max_orig_score))

            # Calculate composite rerank score
            computed_rerank_score = (
                self.retrieval_weight * norm_retrieval
                + self.term_coverage_weight * coverage
                + self.exact_phrase_bonus * exact_match
                + self.header_bonus * header_match
            )

            # Create updated candidate copy preserving original telemetry
            new_cand = RetrievalResult(
                chunk_id=cand.chunk_id,
                document_id=cand.document_id,
                text=cand.text,
                source_path=cand.source_path,
                metadata=cand.metadata,
                strategy=cand.strategy,
                score=computed_rerank_score,
                semantic_score=cand.semantic_score,
                keyword_score=cand.keyword_score,
                fusion_score=cand.fusion_score,
                rerank_score=computed_rerank_score,
                rank=cand.rank,
            )
            reranked_items.append(new_cand)

        # Deterministic sort: descending by rerank_score, ascending by chunk_id
        reranked_items.sort(key=lambda item: (-item.score, item.chunk_id))

        if top_k is not None and top_k > 0:
            reranked_items = reranked_items[:top_k]

        # Update final rank positions
        for idx, item in enumerate(reranked_items, start=1):
            item.rank = idx

        return reranked_items


class CrossEncoderReranker(BaseReranker):
    """
    Adapter for neural cross-encoder models (e.g., ms-marco-MiniLM-L-6-v2).
    
    NOTE: Requires `sentence-transformers` library. Raises `OptionalDependencyError`
    if the dependency is absent.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    def _ensure_model_loaded(self) -> Any:
        """Dynamically imports and initializes sentence_transformers.CrossEncoder."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import CrossEncoder  # type: ignore
        except ImportError as e:
            raise OptionalDependencyError(
                f"The 'sentence-transformers' library is required to use CrossEncoderReranker ('{self.model_name}').",
                package_name="sentence-transformers",
                install_cmd="pip install sentence-transformers",
            ) from e

        try:
            self._model = CrossEncoder(self.model_name, device=self.device)
            return self._model
        except Exception as e:
            raise RerankingError(
                f"Failed to initialize CrossEncoder model '{self.model_name}': {e}"
            ) from e

    def rerank(
        self,
        query: str,
        candidates: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """Reranks candidate pairs using neural CrossEncoder."""
        if not candidates:
            return []

        model = self._ensure_model_loaded()
        pairs = [[query, cand.text] for cand in candidates]

        try:
            scores = model.predict(pairs)
        except Exception as e:
            raise RerankingError(f"CrossEncoder inference failed: {e}") from e

        reranked_items: List[RetrievalResult] = []
        for cand, raw_sc in zip(candidates, scores):
            score_val = float(raw_sc)
            new_cand = RetrievalResult(
                chunk_id=cand.chunk_id,
                document_id=cand.document_id,
                text=cand.text,
                source_path=cand.source_path,
                metadata=cand.metadata,
                strategy=cand.strategy,
                score=score_val,
                semantic_score=cand.semantic_score,
                keyword_score=cand.keyword_score,
                fusion_score=cand.fusion_score,
                rerank_score=score_val,
                rank=cand.rank,
            )
            reranked_items.append(new_cand)

        reranked_items.sort(key=lambda item: (-item.score, item.chunk_id))

        if top_k is not None and top_k > 0:
            reranked_items = reranked_items[:top_k]

        for idx, item in enumerate(reranked_items, start=1):
            item.rank = idx

        return reranked_items
