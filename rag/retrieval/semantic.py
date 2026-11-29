"""semantic.py - Semantic Vector Similarity Retriever.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.3)

Provides:
- SemanticRetriever: Computes cosine similarity between query embeddings and stored
  vector records, applying metadata filters, score thresholds, deterministic tie-breaking,
  and Top-K ranking without re-embedding stored documents.
"""

from typing import List, Dict, Any, Optional, Tuple
import math

from rag.embeddings.base import BaseEmbeddingModel, EmbeddingError
from rag.vector_store.base import BaseVectorStore, VectorRecord
from rag.retrieval.base import BaseRetriever, RetrievalError
from rag.retrieval.models import RetrievalResult, RetrievalStrategy
from rag.retrieval.filters import MetadataFilter


def compute_cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Computes numerically stable cosine similarity between two float vectors.
    Returns float in [-1.0, 1.0].
    """
    if len(vec1) != len(vec2):
        raise ValueError(
            f"Cannot compute cosine similarity: vector lengths differ ({len(vec1)} vs {len(vec2)})"
        )

    dot_product = 0.0
    norm1_sq = 0.0
    norm2_sq = 0.0

    for a, b in zip(vec1, vec2):
        dot_product += a * b
        norm1_sq += a * a
        norm2_sq += b * b

    if norm1_sq <= 1e-12 or norm2_sq <= 1e-12:
        return 0.0

    sim = dot_product / (math.sqrt(norm1_sq) * math.sqrt(norm2_sq))
    # Clamp to [-1.0, 1.0] to account for float precision jitter
    return max(-1.0, min(1.0, sim))


class SemanticRetriever(BaseRetriever):
    """
    Vector similarity retriever utilizing precomputed chunk embeddings.
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedding_model: BaseEmbeddingModel,
    ) -> None:
        if vector_store.dimension != embedding_model.dimension:
            raise ValueError(
                f"Vector store dimension ({vector_store.dimension}) does not match "
                f"embedding model dimension ({embedding_model.dimension})"
            )
        self.vector_store = vector_store
        self.embedding_model = embedding_model

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
    ) -> List[RetrievalResult]:
        """
        Executes semantic vector search for query against stored chunks.
        """
        clean_query = self._validate_query(query, top_k)

        # Handle empty store
        if self.vector_store.count() == 0:
            return []

        # Validate filter schema upfront
        MetadataFilter.validate_filters(filters)

        # Generate query embedding
        try:
            query_vector = self.embedding_model.embed_text(clean_query)
            self.embedding_model.validate_vector(query_vector)
        except Exception as e:
            if not isinstance(e, RetrievalError):
                raise RetrievalError(f"Query embedding generation failed: {e}") from e
            raise

        records = self.vector_store.list_records()
        scored_candidates: List[Tuple[float, VectorRecord]] = []

        for record in records:
            # Check metadata filter
            if not MetadataFilter.matches(
                metadata=record.metadata,
                filters=filters,
                document_id=record.document_id,
                source_path=record.metadata.get("source_path"),
            ):
                continue

            similarity = compute_cosine_similarity(query_vector, record.vector)

            # Apply minimum similarity score threshold
            if min_score is not None and similarity < min_score:
                continue

            scored_candidates.append((similarity, record))

        # Deterministic sort: descending by score, ascending by chunk_id for tie-breaking
        scored_candidates.sort(key=lambda item: (-item[0], item[1].chunk_id))

        top_candidates = scored_candidates[:top_k]
        results: List[RetrievalResult] = []

        for rank_idx, (sim_score, rec) in enumerate(top_candidates, start=1):
            source_path = rec.metadata.get("source_path", "")
            results.append(
                RetrievalResult(
                    chunk_id=rec.chunk_id,
                    document_id=rec.document_id,
                    text=rec.text,
                    source_path=source_path,
                    metadata=rec.metadata,
                    strategy=RetrievalStrategy.SEMANTIC,
                    score=sim_score,
                    semantic_score=sim_score,
                    rank=rank_idx,
                )
            )

        return results
