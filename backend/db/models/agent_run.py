"""agent_run.py - AgentRun ORM Model.

AutoOps AI - Phase 9: System Integration & Web Platform (Subphase 9.2)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from sqlalchemy import DateTime, ForeignKey, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from ..base import Base, TimestampMixin, generate_uuid
from ..exceptions import PersistenceValidationError


_FORBIDDEN_PROVIDER_KEYS = {"api_key", "secret", "password", "token", "private_key", "access_key"}


class AgentRun(Base, TimestampMixin):
    """Records an AI agent execution for an engineering task (never stores secrets)."""

    __tablename__ = "agent_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    task_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("engineering_tasks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    project_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    agent_name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    execution_status: Mapped[str] = mapped_column(String(50), default="queued", nullable=False, index=True)
    provider_info: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    input_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    output_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    execution_metadata: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    error_info: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Relationships
    task: Mapped["EngineeringTask"] = relationship("EngineeringTask", back_populates="agent_runs")
    project: Mapped["Project"] = relationship("Project", back_populates="agent_runs")
    approval_requests: Mapped[List["ApprovalRequest"]] = relationship(
        "ApprovalRequest",
        back_populates="agent_run",
    )
    investigation_reports: Mapped[List["InvestigationReport"]] = relationship(
        "InvestigationReport",
        back_populates="agent_run",
    )

    @validates("task_id", "project_id", "agent_name", "execution_status")
    def _validate_required(self, key: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PersistenceValidationError(f"AgentRun.{key} must be a non-empty string.")
        return value.strip()

    @validates("provider_info")
    def _validate_provider_info(self, _key: str, value: Any) -> Dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise PersistenceValidationError("AgentRun.provider_info must be a dictionary.")
        for k in value.keys():
            if str(k).lower() in _FORBIDDEN_PROVIDER_KEYS:
                raise PersistenceValidationError(
                    f"AgentRun.provider_info must not store sensitive key '{k}'."
                )
        return value

    @validates("execution_metadata")
    def _validate_execution_metadata(self, _key: str, value: Any) -> Dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise PersistenceValidationError("AgentRun.execution_metadata must be a dictionary.")
        return value
