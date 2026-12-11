"""github.py - GitHub Connection & Repository Ingestion ORM Models.

AutoOps AI - Phase 13: Product & Feature Expansion (Subphase 13.1)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from sqlalchemy import BigInteger, Boolean, DateTime, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from ..base import Base, TimestampMixin, generate_uuid, utc_now


class GitHubConnection(Base):
    """Stores an authenticated user's encrypted GitHub credential metadata."""

    __tablename__ = "github_connections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    github_user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    github_login: Mapped[str] = mapped_column(String(120), nullable=False)
    auth_type: Mapped[str] = mapped_column(String(32), default="pat", nullable=False)
    encrypted_token: Mapped[str] = mapped_column(Text, nullable=False)
    token_hint: Mapped[str] = mapped_column(String(32), nullable=False)
    scopes: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="active", nullable=False, index=True)
    connected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    last_verified_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class ConnectedRepository(Base, TimestampMixin):
    """Associates an authorized GitHub repository with an AutoOps Project and tracks RAG ingestion."""

    __tablename__ = "connected_repositories"
    __table_args__ = (
        UniqueConstraint("project_id", "full_name", name="uq_connected_repos_project_full_name"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    connection_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("github_connections.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    github_repo_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    owner: Mapped[str] = mapped_column(String(120), nullable=False)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    default_branch: Mapped[str] = mapped_column(String(120), default="main", nullable=False)
    selected_branch: Mapped[str] = mapped_column(String(120), default="main", nullable=False)
    is_private: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    html_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    ingestion_status: Mapped[str] = mapped_column(String(32), default="not_indexed", nullable=False, index=True)
    last_commit_sha: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    last_indexed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    indexed_files_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    indexed_chunks_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    skipped_files_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_bytes_indexed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    repo_metadata: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class RepositoryFileIndex(Base):
    """Tracks individual indexed files per repository/branch for incremental diff & deduplication."""

    __tablename__ = "repository_file_indexes"
    __table_args__ = (
        UniqueConstraint("repository_id", "branch", "file_path", name="uq_repo_file_branch_path"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    repository_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("connected_repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    project_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    branch: Mapped[str] = mapped_column(String(120), nullable=False)
    blob_sha: Mapped[str] = mapped_column(String(64), nullable=False)
    commit_sha: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    indexed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
