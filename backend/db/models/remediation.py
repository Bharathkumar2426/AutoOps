"""remediation.py - Autonomous Code Remediation & Self-Healing ORM Model.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.6)
"""

from datetime import datetime
from typing import Any, Dict, Optional
from sqlalchemy import DateTime, ForeignKey, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from ..base import Base, TimestampMixin, generate_uuid


class RemediationRequest(Base, TimestampMixin):
    """Tracks evidence-backed code remediation proposals, validation, approval, apply & rollback."""

    __tablename__ = "remediation_requests"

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
    report_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("investigation_reports.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    approval_request_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("approval_requests.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_by_user_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(32), default="pending_approval", nullable=False, index=True)
    target_file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    original_file_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    root_cause_summary: Mapped[str] = mapped_column(Text, nullable=False)
    proposed_fix_rationale: Mapped[str] = mapped_column(Text, nullable=False)
    expected_outcome: Mapped[str] = mapped_column(Text, nullable=False)
    risks_summary: Mapped[str] = mapped_column(Text, nullable=False)
    unified_diff: Mapped[str] = mapped_column(Text, nullable=False)
    modified_content: Mapped[str] = mapped_column(Text, nullable=False)
    validation_status: Mapped[str] = mapped_column(String(32), default="unavailable", nullable=False)
    validation_results: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    execution_result: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    rollback_result: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    decided_by_user_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    decision_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    decided_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    applied_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    rolled_back_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
