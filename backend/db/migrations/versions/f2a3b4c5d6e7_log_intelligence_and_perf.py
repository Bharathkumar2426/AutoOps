"""log_intelligence_and_perf

Revision ID: f2a3b4c5d6e7
Revises: e1f2a3b4c5d6
Create Date: 2026-12-11 11:25:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "f2a3b4c5d6e7"
down_revision: Union[str, Sequence[str], None] = "e1f2a3b4c5d6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create log_entries and performance_test_runs tables."""
    op.create_table(
        "log_entries",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("source_name", sa.String(length=255), nullable=False),
        sa.Column("source_type", sa.String(length=64), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("severity", sa.String(length=32), nullable=False),
        sa.Column("service_name", sa.String(length=128), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=True),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("signature_hash", sa.String(length=64), nullable=False),
        sa.Column("normalized_signature", sa.String(length=512), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("exception_type", sa.String(length=255), nullable=True),
        sa.Column("stack_trace_excerpt", sa.Text(), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_log_entries_project_id", "log_entries", ["project_id"], unique=False)
    op.create_index("ix_log_entries_occurred_at", "log_entries", ["occurred_at"], unique=False)
    op.create_index("ix_log_entries_severity", "log_entries", ["severity"], unique=False)
    op.create_index("ix_log_entries_service_name", "log_entries", ["service_name"], unique=False)
    op.create_index("ix_log_entries_request_id", "log_entries", ["request_id"], unique=False)
    op.create_index("ix_log_entries_category", "log_entries", ["category"], unique=False)
    op.create_index("ix_log_entries_signature_hash", "log_entries", ["signature_hash"], unique=False)

    op.create_table(
        "performance_test_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("website_id", sa.String(length=36), nullable=True),
        sa.Column("triggered_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("target_url", sa.String(length=2048), nullable=False),
        sa.Column("target_type", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("total_requests", sa.Integer(), nullable=False),
        sa.Column("concurrency", sa.Integer(), nullable=False),
        sa.Column("timeout_seconds", sa.Float(), nullable=False),
        sa.Column("max_duration_seconds", sa.Float(), nullable=False),
        sa.Column("completed_requests", sa.Integer(), nullable=False),
        sa.Column("failed_requests", sa.Integer(), nullable=False),
        sa.Column("error_rate", sa.Float(), nullable=False),
        sa.Column("throughput_rps", sa.Float(), nullable=False),
        sa.Column("avg_latency_ms", sa.Float(), nullable=False),
        sa.Column("p50_latency_ms", sa.Float(), nullable=False),
        sa.Column("p95_latency_ms", sa.Float(), nullable=False),
        sa.Column("p99_latency_ms", sa.Float(), nullable=False),
        sa.Column("findings", sa.JSON(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["triggered_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["website_id"], ["project_websites.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_performance_test_runs_project_id", "performance_test_runs", ["project_id"], unique=False)
    op.create_index("ix_performance_test_runs_website_id", "performance_test_runs", ["website_id"], unique=False)
    op.create_index("ix_performance_test_runs_triggered_by_user_id", "performance_test_runs", ["triggered_by_user_id"], unique=False)
    op.create_index("ix_performance_test_runs_status", "performance_test_runs", ["status"], unique=False)


def downgrade() -> None:
    """Drop performance_test_runs and log_entries tables."""
    op.drop_index("ix_performance_test_runs_status", table_name="performance_test_runs")
    op.drop_index("ix_performance_test_runs_triggered_by_user_id", table_name="performance_test_runs")
    op.drop_index("ix_performance_test_runs_website_id", table_name="performance_test_runs")
    op.drop_index("ix_performance_test_runs_project_id", table_name="performance_test_runs")
    op.drop_table("performance_test_runs")

    op.drop_index("ix_log_entries_signature_hash", table_name="log_entries")
    op.drop_index("ix_log_entries_category", table_name="log_entries")
    op.drop_index("ix_log_entries_request_id", table_name="log_entries")
    op.drop_index("ix_log_entries_service_name", table_name="log_entries")
    op.drop_index("ix_log_entries_severity", table_name="log_entries")
    op.drop_index("ix_log_entries_occurred_at", table_name="log_entries")
    op.drop_index("ix_log_entries_project_id", table_name="log_entries")
    op.drop_table("log_entries")
