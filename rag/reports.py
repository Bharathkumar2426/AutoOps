"""reports.py - Standardized Engineering Investigation Report Model.

AutoOps AI - Phase 7: Retrieval-Augmented Generation (Subphase 7.5)

Provides:
- EngineeringInvestigationReport: Comprehensive, audit-ready structured report container
  capturing observed facts, diagnostic hypotheses, supporting evidence, source citations,
  verification plans, sufficiency indicators, provider/model attribution, simulation flags,
  and embedding diagnostics.
- get_embedding_diagnostics: Utility reporting whether embeddings are genuine semantic vectors
  or deterministic lexical/mock fallbacks.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import json
import time

from rag.embeddings.base import BaseEmbeddingModel
from rag.retrieval.models import RetrievalResult


def get_embedding_diagnostics(embedding_model: Optional[BaseEmbeddingModel]) -> Dict[str, Any]:
    """
    Produces transparent diagnostics on the active embedding implementation,
    explicitly distinguishing genuine neural semantic embeddings from lexical/mock fallbacks.
    """
    if embedding_model is None:
        return {
            "model_name": "none",
            "provider": "none",
            "dimension": 0,
            "is_semantic": False,
            "nature": "unconfigured",
            "limitation": "No embedding model is configured.",
        }

    is_sem = bool(getattr(embedding_model, "is_semantic", False))
    name = getattr(embedding_model, "model_name", "unknown")
    dim = getattr(embedding_model, "dimension", 0)
    meta = getattr(embedding_model, "metadata", {}) if hasattr(embedding_model, "metadata") else {}
    provider = meta.get("provider", "sentence-transformers" if is_sem else "mock")

    if is_sem:
        nature = "genuine_semantic"
        limitation = "Neural dense representations from SentenceTransformers capturing semantic meaning and context."
    else:
        nature = "lexical_mock_fallback"
        limitation = (
            "Deterministic hash/lexical projection. Suitable for offline testing and exact term matching; "
            "does not capture deep semantic word similarities without sentence-transformers."
        )

    return {
        "model_name": name,
        "provider": provider,
        "dimension": dim,
        "is_semantic": is_sem,
        "nature": nature,
        "limitation": limitation,
    }


@dataclass
class EngineeringInvestigationReport:
    """
    Standardized, consumption-ready Engineering Investigation Report.
    
    Guarantees:
    - Observed facts are strictly separated from diagnostic hypotheses.
    - Suggested fixes carry explicit disclaimers (fixes are proposals, not applied changes).
    - Source files and chunk IDs are explicitly attributed.
    - Transparently declares whether execution used a real or simulated LLM provider.
    - Reports embedding diagnostics clearly.
    """
    title: str
    question: str
    summary: str
    observed_facts: List[str] = field(default_factory=list)
    supporting_evidence: List[Dict[str, Any]] = field(default_factory=list)
    relevant_files: List[str] = field(default_factory=list)
    possible_root_causes: List[str] = field(default_factory=list)
    evidence_sufficiency: str = "sufficient"  # "sufficient", "partial", "insufficient"
    sufficiency_explanation: str = ""
    recommended_diagnostic_steps: List[str] = field(default_factory=list)
    suggested_fixes: List[str] = field(default_factory=list)
    verification_plan: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    provider: Optional[str] = None
    model: Optional[str] = None
    is_simulated: bool = False
    embedding_diagnostics: Dict[str, Any] = field(default_factory=dict)
    execution_metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    FIX_DISCLAIMER = "DISCLAIMER: Suggested fixes are conceptual recommendations based on evidence. They have NOT been automatically applied or verified."

    def __post_init__(self):
        # Ensure suggested fixes carry the safety disclaimer if any fixes are present
        if self.suggested_fixes and not any(self.FIX_DISCLAIMER in f for f in self.suggested_fixes):
            self.suggested_fixes.append(self.FIX_DISCLAIMER)

        if not self.sufficiency_explanation:
            if self.evidence_sufficiency == "sufficient":
                self.sufficiency_explanation = "Direct evidence from project files and logs was retrieved to answer the question."
            elif self.evidence_sufficiency == "partial":
                self.sufficiency_explanation = "Some relevant files were retrieved, but full context may require additional repository indexing."
            else:
                self.sufficiency_explanation = "No matching repository evidence was found for the given query."

    def to_dict(self) -> Dict[str, Any]:
        """Serializes report to dictionary."""
        return {
            "title": self.title,
            "question": self.question,
            "summary": self.summary,
            "observed_facts": list(self.observed_facts),
            "supporting_evidence": [e.copy() for e in self.supporting_evidence],
            "relevant_files": list(self.relevant_files),
            "possible_root_causes": list(self.possible_root_causes),
            "evidence_sufficiency": self.evidence_sufficiency,
            "sufficiency_explanation": self.sufficiency_explanation,
            "recommended_diagnostic_steps": list(self.recommended_diagnostic_steps),
            "suggested_fixes": list(self.suggested_fixes),
            "verification_plan": list(self.verification_plan),
            "warnings": list(self.warnings),
            "provider": self.provider,
            "model": self.model,
            "is_simulated": self.is_simulated,
            "embedding_diagnostics": self.embedding_diagnostics.copy(),
            "execution_metadata": self.execution_metadata.copy(),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EngineeringInvestigationReport":
        """Reconstructs report from dictionary."""
        return cls(
            title=data["title"],
            question=data["question"],
            summary=data["summary"],
            observed_facts=list(data.get("observed_facts", [])),
            supporting_evidence=list(data.get("supporting_evidence", [])),
            relevant_files=list(data.get("relevant_files", [])),
            possible_root_causes=list(data.get("possible_root_causes", [])),
            evidence_sufficiency=data.get("evidence_sufficiency", "sufficient"),
            sufficiency_explanation=data.get("sufficiency_explanation", ""),
            recommended_diagnostic_steps=list(data.get("recommended_diagnostic_steps", [])),
            suggested_fixes=list(data.get("suggested_fixes", [])),
            verification_plan=list(data.get("verification_plan", [])),
            warnings=list(data.get("warnings", [])),
            provider=data.get("provider"),
            model=data.get("model"),
            is_simulated=data.get("is_simulated", False),
            embedding_diagnostics=data.get("embedding_diagnostics", {}).copy(),
            execution_metadata=data.get("execution_metadata", {}).copy(),
            created_at=data.get("created_at", time.time()),
        )

    def to_json(self, indent: int = 2) -> str:
        """Serializes report into JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def format_markdown(self) -> str:
        """Formats report as human-readable GitHub-flavored Markdown."""
        lines = []
        lines.append(f"# {self.title}")
        lines.append(f"**Original Question / Problem:** {self.question}\n")

        # Provider & Simulation status header
        sim_str = " (SIMULATED MOCK EXECUTION)" if self.is_simulated else " (GENUINE LLM EXECUTION)"
        prov_info = f"`{self.provider}:{self.model}`" if self.provider else "`unspecified`"
        lines.append(f"**LLM Provider:** {prov_info}{sim_str}")

        # Embedding info
        if self.embedding_diagnostics:
            emb_sem = "Genuine Semantic" if self.embedding_diagnostics.get("is_semantic") else "Lexical/Mock Fallback"
            lines.append(f"**Embedding Model:** `{self.embedding_diagnostics.get('model_name')}` ({emb_sem})")

        lines.append(f"**Evidence Sufficiency:** `{self.evidence_sufficiency.upper()}` - {self.sufficiency_explanation}\n")

        lines.append("## Executive Summary")
        lines.append(self.summary + "\n")

        if self.observed_facts:
            lines.append("## Observed Facts (Direct Repository Evidence)")
            for fact in self.observed_facts:
                lines.append(f"- {fact}")
            lines.append("")

        if self.possible_root_causes:
            lines.append("## Possible Root Causes (Hypotheses)")
            for cause in self.possible_root_causes:
                lines.append(f"- ? {cause}")
            lines.append("")

        if self.relevant_files:
            lines.append("## Relevant Files & Citations")
            for f in self.relevant_files:
                lines.append(f"- `{f}`")
            lines.append("")

        if self.supporting_evidence:
            lines.append("## Supporting Evidence Chunks")
            for idx, ev in enumerate(self.supporting_evidence, start=1):
                chunk_id = ev.get("chunk_id", "unknown")
                source = ev.get("source_path", "unknown")
                score = ev.get("score", 0.0)
                excerpt = ev.get("excerpt", "").strip()
                lines.append(f"### Evidence #{idx}: `{source}` (Chunk: `{chunk_id}`, Score: {score:.4f})")
                lines.append(f"```\n{excerpt}\n```")
            lines.append("")

        if self.recommended_diagnostic_steps:
            lines.append("## Recommended Diagnostic Steps")
            for idx, step in enumerate(self.recommended_diagnostic_steps, start=1):
                lines.append(f"{idx}. {step}")
            lines.append("")

        if self.suggested_fixes:
            lines.append("## Suggested Fixes (Conceptual Only)")
            for fix in self.suggested_fixes:
                if fix == self.FIX_DISCLAIMER:
                    lines.append(f"> ⚠️ **{fix}**")
                else:
                    lines.append(f"- {fix}")
            lines.append("")

        if self.verification_plan:
            lines.append("## Verification Plan")
            for idx, step in enumerate(self.verification_plan, start=1):
                lines.append(f"{idx}. {step}")
            lines.append("")

        if self.warnings:
            lines.append("## Warnings & Limitations")
            for w in self.warnings:
                lines.append(f"> ⚠️ {w}")
            lines.append("")

        return "\n".join(lines)
