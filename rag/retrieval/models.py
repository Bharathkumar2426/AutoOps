"""models.py - Standardized Retrieval Result and Query Data Models.

AutoOps AI - Phase 7: RAG Fundamentals and Knowledge Ingestion (Subphase 7.3)

Provides:
- RetrievalStrategy: Enum defining retrieval modes (SEMANTIC, KEYWORD, HYBRID).
- RetrievalResult: Standard container representing a retrieved chunk with granular
  scoring attribution (semantic, keyword, fusion, reranking), ranking, and metadata.
- RetrievalQuery: Structured container for search requests and parameters.
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass, field
import enum


class RetrievalStrategy(str, enum.Enum):
    """Supported retrieval strategies."""
    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


@dataclass
class RetrievalResult:
    """
    Standardized result representation for a single retrieved knowledge chunk.
    
    Preserves original document and chunk metadata, source paths, and transparent
    scoring telemetry across retrieval and reranking phases.
    """
    chunk_id: str
    document_id: str
    text: str
    source_path: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    score: float = 0.0                      # Final ranking score
    semantic_score: Optional[float] = None  # Raw cosine similarity score (if semantic/hybrid)
    keyword_score: Optional[float] = None   # Raw keyword matching score (if keyword/hybrid)
    fusion_score: Optional[float] = None    # Reciprocal Rank Fusion score (if hybrid)
    rerank_score: Optional[float] = None    # Reranking score (if reranked)
    rank: int = 1                           # 1-indexed rank in returned candidates

    def to_dict(self) -> Dict[str, Any]:
        """Serializes result into a dictionary structure."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "text": self.text,
            "source_path": self.source_path,
            "metadata": self.metadata.copy(),
            "strategy": self.strategy.value if isinstance(self.strategy, RetrievalStrategy) else self.strategy,
            "score": round(self.score, 6),
            "semantic_score": round(self.semantic_score, 6) if self.semantic_score is not None else None,
            "keyword_score": round(self.keyword_score, 6) if self.keyword_score is not None else None,
            "fusion_score": round(self.fusion_score, 6) if self.fusion_score is not None else None,
            "rerank_score": round(self.rerank_score, 6) if self.rerank_score is not None else None,
            "rank": self.rank,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetrievalResult":
        """Reconstructs a RetrievalResult from a dictionary."""
        strat = data.get("strategy", RetrievalStrategy.HYBRID)
        if isinstance(strat, str):
            strat = RetrievalStrategy(strat)
        return cls(
            chunk_id=data["chunk_id"],
            document_id=data["document_id"],
            text=data["text"],
            source_path=data.get("source_path", ""),
            metadata=data.get("metadata", {}).copy(),
            strategy=strat,
            score=data.get("score", 0.0),
            semantic_score=data.get("semantic_score"),
            keyword_score=data.get("keyword_score"),
            fusion_score=data.get("fusion_score"),
            rerank_score=data.get("rerank_score"),
            rank=data.get("rank", 1),
        )


@dataclass
class RetrievalQuery:
    """Structured search query specification."""
    query: str
    top_k: int = 5
    strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    filters: Optional[Dict[str, Any]] = None
    min_score: Optional[float] = None
    rerank: bool = False
