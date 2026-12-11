"""website.py - Project Website Registration, Analysis Runs, and Discovered Pages ORM Models.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.2)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from sqlalchemy import BigInteger, DateTime, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from ..base import Base, TimestampMixin, generate_uuid, utc_now


class ProjectWebsite(Base, TimestampMixin):
    """Represents a validated public HTTP/HTTPS website registered under an AutoOps Project."""

    __tablename__ = "project_websites"
    __table_args__ = (
        UniqueConstraint("project_id", "normalized_url", name="uq_project_websites_project_url"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    created_by_user_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    submitted_url: Mapped[str] = mapped_column(String(2048), nullable=False)
    normalized_url: Mapped[str] = mapped_column(String(2048), nullable=False)
    domain: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    scheme: Mapped[str] = mapped_column(String(16), nullable=False)
    title: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    canonical_url: Mapped[Optional[str]] = mapped_column(String(2048), nullable=True)
    analysis_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False, index=True)
    last_analysis_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    last_analyzed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    discovered_pages_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    indexed_chunks_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    website_metadata: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class WebsiteAnalysisRun(Base, TimestampMixin):
    """Tracks an execution of website discovery, structured analysis, and RAG indexing."""

    __tablename__ = "website_analysis_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    website_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("project_websites.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    project_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    triggered_by_user_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False, index=True)
    max_pages: Mapped[int] = mapped_column(Integer, default=20, nullable=False)
    max_depth: Mapped[int] = mapped_column(Integer, default=2, nullable=False)
    pages_discovered: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    pages_failed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_bytes_fetched: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    indexed_chunks_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    structured_summary: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    warnings: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    rag_index_ref: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class WebsitePage(Base):
    """Stores structured discovery metadata and sanitized excerpt for a crawled website page."""

    __tablename__ = "website_pages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    website_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("project_websites.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    analysis_run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("website_analysis_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    project_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    url: Mapped[str] = mapped_column(String(2048), nullable=False)
    canonical_url: Mapped[Optional[str]] = mapped_column(String(2048), nullable=True)
    status_code: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    content_type: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    depth: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    title: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    meta_description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    page_category: Mapped[str] = mapped_column(String(64), default="general", nullable=False, index=True)
    category_evidence: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    headings: Mapped[List[Dict[str, str]]] = mapped_column(JSON, default=list, nullable=False)
    internal_links: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    external_links: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    navigation_items: Mapped[List[Dict[str, str]]] = mapped_column(JSON, default=list, nullable=False)
    images: Mapped[List[Dict[str, str]]] = mapped_column(JSON, default=list, nullable=False)
    forms: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    technology_indicators: Mapped[List[Dict[str, str]]] = mapped_column(JSON, default=list, nullable=False)
    sanitized_text_excerpt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    content_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
