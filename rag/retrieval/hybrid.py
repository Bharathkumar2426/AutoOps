"""hybrid.py - Hybrid Retrieval with Reciprocal Rank Fusion (RRF).

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.3)

Provides:
- HybridRetriever: Integrates semantic vector similarity with lexical keyword search
  using Reciprocal Rank Fusion (RRF), eliminating duplicates and preserving individual
  scoring attribution.
"""

from typing import List, Dict, Any, Optional
from collections import OrderedDict

from rag.retrieval.base import BaseRetriever
from rag.retrieval.semantic import SemanticRetriever
from rag.retrieval.keyword import KeywordRetriever
from rag.retrieval.models import RetrievalResult, RetrievalStrategy
from rag.retrieval.filters import MetadataFilter


class HybridRetriever(BaseRetriever):
    """
    Combined retriever employing Reciprocal Rank Fusion (RRF) across semantic
    and keyword retrieval streams.
    
    RRF Formula:
        RRF_Score(d) = (w_sem / (k + rank_sem(d))) + (w_kw / (k + rank_kw(d)))
    """

    def __init__(
        self,
        semantic_retriever: SemanticRetriever,
        keyword_retriever: KeywordRetriever,
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        keyword_weight: float = 1.0,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError(f"rrf_k must be a positive integer, got: {rrf_k}")
        if semantic_weight < 0.0 or keyword_weight < 0.0:
            raise ValueError("Retrieval weights must be non-negative.")
        if semantic_weight == 0.0 and keyword_weight == 0.0:
            raise ValueError("At least one retrieval weight must be positive.")

        self.semantic_retriever = semantic_retriever
        self.keyword_retriever = keyword_retriever
        self.rrf_k = rrf_k
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
    ) -> List[RetrievalResult]:
        """
        Executes hybrid retrieval by querying semantic and keyword retrievers,
        fusing candidates via RRF, eliminating duplicates, and applying top_k.
        """
        clean_query = self._validate_query(query, top_k)
        MetadataFilter.validate_filters(filters)

        # Retrieve candidate pool from both strategies (fetch more candidates to allow meaningful fusion)
        pool_size = max(top_k * 3, 20)

        semantic_candidates = self.semantic_retriever.retrieve(
            query=clean_query,
            top_k=pool_size,
            filters=filters,
        )

        keyword_candidates = self.keyword_retriever.retrieve(
            query=clean_query,
            top_k=pool_size,
            filters=filters,
        )

        if not semantic_candidates and not keyword_candidates:
            return []

        # Map by chunk_id to accumulate RRF scores and record attributes
        fused_items: Dict[str, Dict[str, Any]] = {}

        # 1. Process Semantic candidates
        for sem_res in semantic_candidates:
            cid = sem_res.chunk_id
            rrf_contrib = self.semantic_weight / (self.rrf_k + sem_res.rank)
            fused_items[cid] = {
                "chunk_id": cid,
                "document_id": sem_res.document_id,
                "text": sem_res.text,
                "source_path": sem_res.source_path,
                "metadata": sem_res.metadata,
                "rrf_score": rrf_contrib,
                "semantic_score": sem_res.score,
                "keyword_score": None,
            }

        # 2. Process Keyword candidates
        for kw_res in keyword_candidates:
            cid = kw_res.chunk_id
            rrf_contrib = self.keyword_weight / (self.rrf_k + kw_res.rank)
            if cid in fused_items:
                # Merge into existing item
                fused_items[cid]["rrf_score"] += rrf_contrib
                fused_items[cid]["keyword_score"] = kw_res.score
            else:
                fused_items[cid] = {
                    "chunk_id": cid,
                    "document_id": kw_res.document_id,
                    "text": kw_res.text,
                    "source_path": kw_res.source_path,
                    "metadata": kw_res.metadata,
                    "rrf_score": rrf_contrib,
                    "semantic_score": None,
                    "keyword_score": kw_res.score,
                }

        # Filter by min_score if specified (applied to rrf_score)
        scored_list = list(fused_items.values())
        if min_score is not None:
            scored_list = [item for item in scored_list if item["rrf_score"] >= min_score]

        # Deterministic sort: descending by rrf_score, ascending by chunk_id
        scored_list.sort(key=lambda item: (-item["rrf_score"], item["chunk_id"]))

        top_items = scored_list[:top_k]
        results: List[RetrievalResult] = []

        for rank_idx, item in enumerate(top_items, start=1):
            results.append(
                RetrievalResult(
                    chunk_id=item["chunk_id"],
                    document_id=item["document_id"],
                    text=item["text"],
                    source_path=item["source_path"],
                    metadata=item["metadata"],
                    strategy=RetrievalStrategy.HYBRID,
                    score=item["rrf_score"],
                    semantic_score=item["semantic_score"],
                    keyword_score=item["keyword_score"],
                    fusion_score=item["rrf_score"],
                    rank=rank_idx,
                )
            )

        return results
