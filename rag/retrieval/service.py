"""service.py - Unified Information Retrieval Service.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.3)

Provides:
- RetrievalService: Centralized retrieval gateway coordinating Semantic, Keyword,
  and Hybrid search strategies, metadata filtering, and optional reranking with
  consistent result formatting and resilient error handling.
"""

from typing import List, Dict, Any, Optional
import logging

from rag.embeddings.base import BaseEmbeddingModel
from rag.vector_store.base import BaseVectorStore
from rag.retrieval.base import BaseRetriever, RetrievalError, InvalidQueryError
from rag.retrieval.models import RetrievalResult, RetrievalStrategy, RetrievalQuery
from rag.retrieval.semantic import SemanticRetriever
from rag.retrieval.keyword import KeywordRetriever
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.reranking import BaseReranker, LexicalContextReranker, RerankingError
from rag.retrieval.filters import MetadataFilter, InvalidFilterError

logger = logging.getLogger(__name__)


class RetrievalService:
    """
    Unified retrieval service for AutoOps.
    
    Provides a standardized search interface across Semantic, Keyword, and Hybrid
    retrieval pipelines, with metadata filtering and optional candidate reranking.
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedding_model: BaseEmbeddingModel,
        reranker: Optional[BaseReranker] = None,
        default_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID,
        default_top_k: int = 5,
        default_min_score: Optional[float] = None,
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        keyword_weight: float = 1.0,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.reranker = reranker or LexicalContextReranker()
        self.default_strategy = default_strategy
        self.default_top_k = default_top_k
        self.default_min_score = default_min_score

        # Instantiate modular retriever instances
        self.semantic_retriever = SemanticRetriever(
            vector_store=self.vector_store,
            embedding_model=self.embedding_model,
        )
        self.keyword_retriever = KeywordRetriever(
            vector_store=self.vector_store,
        )
        self.hybrid_retriever = HybridRetriever(
            semantic_retriever=self.semantic_retriever,
            keyword_retriever=self.keyword_retriever,
            rrf_k=rrf_k,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

    def search(
        self,
        query: str,
        strategy: Optional[RetrievalStrategy] = None,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
        rerank: bool = False,
    ) -> List[RetrievalResult]:
        """
        Executes unified search according to specified strategy, filters, and reranking flag.
        """
        if not isinstance(query, str) or not query.strip():
            raise InvalidQueryError("Query must be a non-empty string.")

        chosen_strat = strategy or self.default_strategy
        if isinstance(chosen_strat, str):
            chosen_strat = RetrievalStrategy(chosen_strat)

        actual_top_k = top_k if (top_k is not None and top_k > 0) else self.default_top_k
        actual_min_score = min_score if min_score is not None else self.default_min_score

        # If store has no records, immediately return empty results
        if self.vector_store.count() == 0:
            return []

        # Validate filter schema
        MetadataFilter.validate_filters(filters)

        # Select retriever strategy
        retriever: BaseRetriever
        if chosen_strat == RetrievalStrategy.SEMANTIC:
            retriever = self.semantic_retriever
        elif chosen_strat == RetrievalStrategy.KEYWORD:
            retriever = self.keyword_retriever
        elif chosen_strat == RetrievalStrategy.HYBRID:
            retriever = self.hybrid_retriever
        else:
            raise ValueError(f"Unsupported retrieval strategy: {chosen_strat}")

        # Execute primary retrieval
        # If reranking is enabled, retrieve an expanded pool of candidates
        fetch_k = max(actual_top_k * 2, 10) if rerank else actual_top_k
        results = retriever.retrieve(
            query=query,
            top_k=fetch_k,
            filters=filters,
            min_score=actual_min_score,
        )

        # Execute optional reranking
        if rerank and self.reranker is not None and results:
            try:
                results = self.reranker.rerank(
                    query=query,
                    candidates=results,
                    top_k=actual_top_k,
                )
            except Exception as e:
                logger.warning(
                    f"Reranking failed ({e}); falling back to initial retrieval ordering."
                )
                results = results[:actual_top_k]
                for idx, r in enumerate(results, start=1):
                    r.rank = idx
        elif rerank:
            results = results[:actual_top_k]

        return results

    def search_semantic(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievalResult]:
        """Convenience method for semantic search."""
        return self.search(
            query=query,
            strategy=RetrievalStrategy.SEMANTIC,
            top_k=top_k,
            min_score=min_score,
            filters=filters,
            rerank=False,
        )

    def search_keyword(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievalResult]:
        """Convenience method for keyword search."""
        return self.search(
            query=query,
            strategy=RetrievalStrategy.KEYWORD,
            top_k=top_k,
            min_score=min_score,
            filters=filters,
            rerank=False,
        )

    def search_hybrid(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
        rerank: bool = False,
    ) -> List[RetrievalResult]:
        """Convenience method for hybrid search with optional reranking."""
        return self.search(
            query=query,
            strategy=RetrievalStrategy.HYBRID,
            top_k=top_k,
            min_score=min_score,
            filters=filters,
            rerank=rerank,
        )
