"""report.py - InvestigationReport ORM Model.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from sqlalchemy import DateTime, Float, ForeignKey, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from ..base import Base, generate_uuid, utc_now
from ..exceptions import PersistenceValidationError


class InvestigationReport(Base):
    """Stores structured findings, evidence references, and recommendations from investigations."""

    __tablename__ = "investigation_reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    task_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("engineering_tasks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    agent_run_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("agent_runs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    report_type: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    findings: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)
    evidence_references: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)
    recommendations: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)
    confidence_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    report_metadata: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )

    # Relationships
    project: Mapped["Project"] = relationship("Project", back_populates="investigation_reports")
    task: Mapped["EngineeringTask"] = relationship("EngineeringTask", back_populates="investigation_reports")
    agent_run: Mapped[Optional["AgentRun"]] = relationship("AgentRun", back_populates="investigation_reports")

    @validates("project_id", "task_id", "report_type", "title", "summary")
    def _validate_required(self, key: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PersistenceValidationError(f"InvestigationReport.{key} must be a non-empty string.")
        return value.strip()

    @validates("findings", "evidence_references", "recommendations")
    def _validate_lists(self, key: str, value: Any) -> List[Any]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise PersistenceValidationError(f"InvestigationReport.{key} must be a JSON-compatible list.")
        return value

    @validates("confidence_score")
    def _validate_confidence(self, _key: str, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        if not isinstance(value, (int, float)) or not (0.0 <= float(value) <= 1.0):
            raise PersistenceValidationError("InvestigationReport.confidence_score must be between 0.0 and 1.0.")
        return float(value)
