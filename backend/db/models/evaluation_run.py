"""evaluation_run.py - AI & RAG Evaluation Run ORM Model.

AutoOps AI - Phase 11: Evaluation, Optimization & Hardening (Subphase 11.1)
"""

from datetime import datetime
from typing import Any, Dict, Optional
from sqlalchemy import Boolean, DateTime, ForeignKey, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, validates

from ..base import Base, generate_uuid, utc_now
from ..exceptions import PersistenceValidationError


class EvaluationRun(Base):
    """Persists an AI/RAG evaluation benchmark run and its structured report."""

    __tablename__ = "evaluation_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    created_by_user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    dataset_id: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    dataset_version: Mapped[str] = mapped_column(String(50), nullable=False)
    execution_mode: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    provider_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_name: Mapped[str] = mapped_column(String(150), nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="completed", nullable=False, index=True)
    passed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    config_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    aggregate_metrics: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    report_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    error_info: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )

    @validates("project_id", "created_by_user_id", "dataset_id", "dataset_version", "execution_mode")
    def _validate_required(self, key: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PersistenceValidationError(f"EvaluationRun.{key} must be a non-empty string.")
        return value.strip()
