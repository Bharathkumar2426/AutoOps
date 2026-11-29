"""models.py - Standardized Evidence-Grounded RAG Response Models.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphase 7.4)

Provides:
- RAGResponse: Complete structured response container encapsulating generated answer,
  grounding evidence, deduplicated sources, distinct facts vs. hypotheses, practical
  recommended actions, sufficiency indicators, provider attribution, and execution telemetry.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import time

from rag.retrieval.models import RetrievalResult, RetrievalStrategy


@dataclass
class RAGResponse:
    """
    Standardized, consumption-ready response from the AutoOps RAG pipeline.
    
    Clearly separates:
    - Retrieved facts directly supported by indexed evidence.
    - LLM-generated explanations and diagnoses.
    - Hypotheses / possible causes (distinguished from verified facts).
    - Recommended diagnostic or verification actions.
    - Full source file and chunk attribution.
    - Simulation flag when mock providers are engaged.
    """
    query: str
    answer: str
    evidence: List[RetrievalResult] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    chunk_ids: List[str] = field(default_factory=list)
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    evidence_sufficiency: str = "sufficient"  # "sufficient", "partial", "insufficient"
    facts: List[str] = field(default_factory=list)
    hypotheses: List[str] = field(default_factory=list)
    recommended_actions: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    provider: Optional[str] = None
    model: Optional[str] = None
    is_simulated: bool = False
    latency_seconds: Optional[float] = None
    execution_metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes response to dictionary format."""
        return {
            "query": self.query,
            "answer": self.answer,
            "evidence": [e.to_dict() for e in self.evidence],
            "sources": list(self.sources),
            "chunk_ids": list(self.chunk_ids),
            "retrieval_strategy": (
                self.retrieval_strategy.value
                if isinstance(self.retrieval_strategy, RetrievalStrategy)
                else str(self.retrieval_strategy)
            ),
            "evidence_sufficiency": self.evidence_sufficiency,
            "facts": list(self.facts),
            "hypotheses": list(self.hypotheses),
            "recommended_actions": list(self.recommended_actions),
            "warnings": list(self.warnings),
            "provider": self.provider,
            "model": self.model,
            "is_simulated": self.is_simulated,
            "latency_seconds": self.latency_seconds,
            "execution_metadata": self.execution_metadata.copy(),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RAGResponse":
        """Reconstructs RAGResponse instance from dictionary."""
        evidence_list = [
            RetrievalResult.from_dict(e) for e in data.get("evidence", [])
        ]
        strat = data.get("retrieval_strategy", RetrievalStrategy.HYBRID)
        if isinstance(strat, str):
            strat = RetrievalStrategy(strat)

        return cls(
            query=data["query"],
            answer=data["answer"],
            evidence=evidence_list,
            sources=list(data.get("sources", [])),
            chunk_ids=list(data.get("chunk_ids", [])),
            retrieval_strategy=strat,
            evidence_sufficiency=data.get("evidence_sufficiency", "sufficient"),
            facts=list(data.get("facts", [])),
            hypotheses=list(data.get("hypotheses", [])),
            recommended_actions=list(data.get("recommended_actions", [])),
            warnings=list(data.get("warnings", [])),
            provider=data.get("provider"),
            model=data.get("model"),
            is_simulated=data.get("is_simulated", False),
            latency_seconds=data.get("latency_seconds"),
            execution_metadata=data.get("execution_metadata", {}).copy(),
            created_at=data.get("created_at", time.time()),
        )

    def format_markdown(self) -> str:
        """Renders response into an audit-ready, readable Markdown report."""
        lines = []
        lines.append("## AutoOps RAG Investigation Report")
        lines.append(f"**Query:** {self.query}")
        
        status_line = f"**Evidence Sufficiency:** `{self.evidence_sufficiency.upper()}`"
        if self.is_simulated:
            status_line += " *(SIMULATED / MOCK PROVIDER)*"
        lines.append(status_line)

        if self.provider:
            lines.append(f"**Model / Provider:** `{self.provider}:{self.model or 'default'}`")

        lines.append("\n### Answer / Investigation Findings")
        lines.append(self.answer)

        if self.facts:
            lines.append("\n### Supporting Facts (Direct Evidence)")
            for f in self.facts:
                lines.append(f"- {f}")

        if self.hypotheses:
            lines.append("\n### Hypotheses & Possible Causes")
            for h in self.hypotheses:
                lines.append(f"- {h}")

        if self.recommended_actions:
            lines.append("\n### Recommended Actions & Verification Steps")
            for a in self.recommended_actions:
                lines.append(f"1. {a}")

        if self.sources:
            lines.append("\n### Supporting Sources")
            for s in self.sources:
                lines.append(f"- `{s}`")

        if self.warnings:
            lines.append("\n### Warnings & Limitations")
            for w in self.warnings:
                lines.append(f"> ⚠️ {w}")

        return "\n".join(lines)
