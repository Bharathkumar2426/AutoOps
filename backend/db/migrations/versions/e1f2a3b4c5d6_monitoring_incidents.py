"""monitoring_incidents

Revision ID: e1f2a3b4c5d6
Revises: d9e4a1b2c3f4
Create Date: 2026-12-11 11:05:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "e1f2a3b4c5d6"
down_revision: Union[str, Sequence[str], None] = "d9e4a1b2c3f4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create monitoring_incidents and monitoring_snapshots tables."""
    op.create_table(
        "monitoring_incidents",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=True),
        sa.Column("component", sa.String(length=64), nullable=False),
        sa.Column("metric_name", sa.String(length=128), nullable=False),
        sa.Column("severity", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("observed_value", sa.Float(), nullable=True),
        sa.Column("threshold_value", sa.Float(), nullable=True),
        sa.Column("occurrence_count", sa.Integer(), nullable=False),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_monitoring_incidents_project_id", "monitoring_incidents", ["project_id"], unique=False)
    op.create_index("ix_monitoring_incidents_component", "monitoring_incidents", ["component"], unique=False)
    op.create_index("ix_monitoring_incidents_metric_name", "monitoring_incidents", ["metric_name"], unique=False)
    op.create_index("ix_monitoring_incidents_status", "monitoring_incidents", ["status"], unique=False)

    op.create_table(
        "monitoring_snapshots",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("overall_status", sa.String(length=32), nullable=False),
        sa.Column("request_count", sa.Integer(), nullable=False),
        sa.Column("error_rate", sa.Float(), nullable=False),
        sa.Column("p95_latency_ms", sa.Float(), nullable=False),
        sa.Column("db_ok", sa.Boolean(), nullable=False),
        sa.Column("db_latency_ms", sa.Float(), nullable=True),
        sa.Column("active_runs", sa.Integer(), nullable=False),
        sa.Column("cpu_percent", sa.Float(), nullable=True),
        sa.Column("memory_percent", sa.Float(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_monitoring_snapshots_recorded_at", "monitoring_snapshots", ["recorded_at"], unique=False)


def downgrade() -> None:
    """Drop monitoring_snapshots and monitoring_incidents tables."""
    op.drop_index("ix_monitoring_snapshots_recorded_at", table_name="monitoring_snapshots")
    op.drop_table("monitoring_snapshots")

    op.drop_index("ix_monitoring_incidents_status", table_name="monitoring_incidents")
    op.drop_index("ix_monitoring_incidents_metric_name", table_name="monitoring_incidents")
    op.drop_index("ix_monitoring_incidents_component", table_name="monitoring_incidents")
    op.drop_index("ix_monitoring_incidents_project_id", table_name="monitoring_incidents")
    op.drop_table("monitoring_incidents")
