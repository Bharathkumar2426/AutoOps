"""github_repository_ingestion

Revision ID: a7c9e21b4f08
Revises: 6e005ece78fa
Create Date: 2026-12-10 21:50:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a7c9e21b4f08"
down_revision: Union[str, Sequence[str], None] = "6e005ece78fa"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "github_connections",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("github_user_id", sa.String(length=64), nullable=False),
        sa.Column("github_login", sa.String(length=120), nullable=False),
        sa.Column("auth_type", sa.String(length=32), nullable=False),
        sa.Column("encrypted_token", sa.Text(), nullable=False),
        sa.Column("token_hint", sa.String(length=32), nullable=False),
        sa.Column("scopes", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("connected_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name=op.f("fk_github_connections_user_id_users"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_github_connections")),
    )
    op.create_index(op.f("ix_github_connections_status"), "github_connections", ["status"], unique=False)
    op.create_index(op.f("ix_github_connections_user_id"), "github_connections", ["user_id"], unique=False)

    op.create_table(
        "connected_repositories",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("connection_id", sa.String(length=36), nullable=True),
        sa.Column("github_repo_id", sa.Integer(), nullable=False),
        sa.Column("full_name", sa.String(length=255), nullable=False),
        sa.Column("owner", sa.String(length=120), nullable=False),
        sa.Column("name", sa.String(length=150), nullable=False),
        sa.Column("default_branch", sa.String(length=120), nullable=False),
        sa.Column("selected_branch", sa.String(length=120), nullable=False),
        sa.Column("is_private", sa.Boolean(), nullable=False),
        sa.Column("html_url", sa.String(length=500), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("ingestion_status", sa.String(length=32), nullable=False),
        sa.Column("last_commit_sha", sa.String(length=64), nullable=True),
        sa.Column("last_indexed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("indexed_files_count", sa.Integer(), nullable=False),
        sa.Column("indexed_chunks_count", sa.Integer(), nullable=False),
        sa.Column("skipped_files_count", sa.Integer(), nullable=False),
        sa.Column("total_bytes_indexed", sa.Integer(), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("repo_metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["connection_id"], ["github_connections.id"], name=op.f("fk_connected_repositories_connection_id_github_connections"), ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], name=op.f("fk_connected_repositories_project_id_projects"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_connected_repositories")),
        sa.UniqueConstraint("project_id", "full_name", name="uq_connected_repos_project_full_name"),
    )
    op.create_index(op.f("ix_connected_repositories_connection_id"), "connected_repositories", ["connection_id"], unique=False)
    op.create_index(op.f("ix_connected_repositories_ingestion_status"), "connected_repositories", ["ingestion_status"], unique=False)
    op.create_index(op.f("ix_connected_repositories_project_id"), "connected_repositories", ["project_id"], unique=False)

    op.create_table(
        "repository_file_indexes",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("repository_id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("file_path", sa.String(length=512), nullable=False),
        sa.Column("branch", sa.String(length=120), nullable=False),
        sa.Column("blob_sha", sa.String(length=64), nullable=False),
        sa.Column("commit_sha", sa.String(length=64), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("indexed_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], name=op.f("fk_repository_file_indexes_project_id_projects"), ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["repository_id"], ["connected_repositories.id"], name=op.f("fk_repository_file_indexes_repository_id_connected_repositories"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_repository_file_indexes")),
        sa.UniqueConstraint("repository_id", "branch", "file_path", name="uq_repo_file_branch_path"),
    )
    op.create_index(op.f("ix_repository_file_indexes_project_id"), "repository_file_indexes", ["project_id"], unique=False)
    op.create_index(op.f("ix_repository_file_indexes_repository_id"), "repository_file_indexes", ["repository_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_repository_file_indexes_repository_id"), table_name="repository_file_indexes")
    op.drop_index(op.f("ix_repository_file_indexes_project_id"), table_name="repository_file_indexes")
    op.drop_table("repository_file_indexes")
    op.drop_index(op.f("ix_connected_repositories_project_id"), table_name="connected_repositories")
    op.drop_index(op.f("ix_connected_repositories_ingestion_status"), table_name="connected_repositories")
    op.drop_index(op.f("ix_connected_repositories_connection_id"), table_name="connected_repositories")
    op.drop_table("connected_repositories")
    op.drop_index(op.f("ix_github_connections_user_id"), table_name="github_connections")
    op.drop_index(op.f("ix_github_connections_status"), table_name="github_connections")
    op.drop_table("github_connections")
