"""website_url_analysis

Revision ID: d9e4a1b2c3f4
Revises: c4d8f912a301
Create Date: 2026-12-11 10:45:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d9e4a1b2c3f4"
down_revision: Union[str, Sequence[str], None] = "c4d8f912a301"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create project_websites, website_analysis_runs, and website_pages tables."""
    op.create_table(
        "project_websites",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("created_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("submitted_url", sa.String(length=2048), nullable=False),
        sa.Column("normalized_url", sa.String(length=2048), nullable=False),
        sa.Column("domain", sa.String(length=255), nullable=False),
        sa.Column("scheme", sa.String(length=16), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("canonical_url", sa.String(length=2048), nullable=True),
        sa.Column("analysis_status", sa.String(length=32), nullable=False),
        sa.Column("last_analysis_id", sa.String(length=36), nullable=True),
        sa.Column("last_analyzed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("discovered_pages_count", sa.Integer(), nullable=False),
        sa.Column("indexed_chunks_count", sa.Integer(), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("website_metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["created_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id", "normalized_url", name="uq_project_websites_project_url"),
    )
    op.create_index("ix_project_websites_project_id", "project_websites", ["project_id"], unique=False)
    op.create_index("ix_project_websites_created_by_user_id", "project_websites", ["created_by_user_id"], unique=False)
    op.create_index("ix_project_websites_domain", "project_websites", ["domain"], unique=False)
    op.create_index("ix_project_websites_analysis_status", "project_websites", ["analysis_status"], unique=False)

    op.create_table(
        "website_analysis_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("website_id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("triggered_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("max_pages", sa.Integer(), nullable=False),
        sa.Column("max_depth", sa.Integer(), nullable=False),
        sa.Column("pages_discovered", sa.Integer(), nullable=False),
        sa.Column("pages_failed", sa.Integer(), nullable=False),
        sa.Column("total_bytes_fetched", sa.BigInteger(), nullable=False),
        sa.Column("indexed_chunks_count", sa.Integer(), nullable=False),
        sa.Column("structured_summary", sa.JSON(), nullable=False),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("rag_index_ref", sa.String(length=512), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["triggered_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["website_id"], ["project_websites.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_website_analysis_runs_website_id", "website_analysis_runs", ["website_id"], unique=False)
    op.create_index("ix_website_analysis_runs_project_id", "website_analysis_runs", ["project_id"], unique=False)
    op.create_index("ix_website_analysis_runs_triggered_by_user_id", "website_analysis_runs", ["triggered_by_user_id"], unique=False)
    op.create_index("ix_website_analysis_runs_status", "website_analysis_runs", ["status"], unique=False)

    op.create_table(
        "website_pages",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("website_id", sa.String(length=36), nullable=False),
        sa.Column("analysis_run_id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("url", sa.String(length=2048), nullable=False),
        sa.Column("canonical_url", sa.String(length=2048), nullable=True),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("content_type", sa.String(length=255), nullable=True),
        sa.Column("depth", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=True),
        sa.Column("meta_description", sa.Text(), nullable=True),
        sa.Column("page_category", sa.String(length=64), nullable=False),
        sa.Column("category_evidence", sa.JSON(), nullable=False),
        sa.Column("headings", sa.JSON(), nullable=False),
        sa.Column("internal_links", sa.JSON(), nullable=False),
        sa.Column("external_links", sa.JSON(), nullable=False),
        sa.Column("navigation_items", sa.JSON(), nullable=False),
        sa.Column("images", sa.JSON(), nullable=False),
        sa.Column("forms", sa.JSON(), nullable=False),
        sa.Column("technology_indicators", sa.JSON(), nullable=False),
        sa.Column("sanitized_text_excerpt", sa.Text(), nullable=True),
        sa.Column("content_hash", sa.String(length=64), nullable=True),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["analysis_run_id"], ["website_analysis_runs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["website_id"], ["project_websites.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_website_pages_website_id", "website_pages", ["website_id"], unique=False)
    op.create_index("ix_website_pages_analysis_run_id", "website_pages", ["analysis_run_id"], unique=False)
    op.create_index("ix_website_pages_project_id", "website_pages", ["project_id"], unique=False)
    op.create_index("ix_website_pages_page_category", "website_pages", ["page_category"], unique=False)


def downgrade() -> None:
    """Drop website_pages, website_analysis_runs, and project_websites tables."""
    op.drop_index("ix_website_pages_page_category", table_name="website_pages")
    op.drop_index("ix_website_pages_project_id", table_name="website_pages")
    op.drop_index("ix_website_pages_analysis_run_id", table_name="website_pages")
    op.drop_index("ix_website_pages_website_id", table_name="website_pages")
    op.drop_table("website_pages")

    op.drop_index("ix_website_analysis_runs_status", table_name="website_analysis_runs")
    op.drop_index("ix_website_analysis_runs_triggered_by_user_id", table_name="website_analysis_runs")
    op.drop_index("ix_website_analysis_runs_project_id", table_name="website_analysis_runs")
    op.drop_index("ix_website_analysis_runs_website_id", table_name="website_analysis_runs")
    op.drop_table("website_analysis_runs")

    op.drop_index("ix_project_websites_analysis_status", table_name="project_websites")
    op.drop_index("ix_project_websites_domain", table_name="project_websites")
    op.drop_index("ix_project_websites_created_by_user_id", table_name="project_websites")
    op.drop_index("ix_project_websites_project_id", table_name="project_websites")
    op.drop_table("project_websites")
