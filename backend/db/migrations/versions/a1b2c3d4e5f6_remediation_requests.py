"""remediation_requests

Revision ID: a1b2c3d4e5f6
Revises: f2a3b4c5d6e7
Create Date: 2026-12-11 12:12:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, Sequence[str], None] = "f2a3b4c5d6e7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create remediation_requests table."""
    op.create_table(
        "remediation_requests",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("project_id", sa.String(length=36), nullable=False),
        sa.Column("task_id", sa.String(length=36), nullable=False),
        sa.Column("report_id", sa.String(length=36), nullable=False),
        sa.Column("approval_request_id", sa.String(length=36), nullable=True),
        sa.Column("created_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("target_file_path", sa.String(length=1024), nullable=False),
        sa.Column("original_file_hash", sa.String(length=64), nullable=False),
        sa.Column("root_cause_summary", sa.Text(), nullable=False),
        sa.Column("proposed_fix_rationale", sa.Text(), nullable=False),
        sa.Column("expected_outcome", sa.Text(), nullable=False),
        sa.Column("risks_summary", sa.Text(), nullable=False),
        sa.Column("unified_diff", sa.Text(), nullable=False),
        sa.Column("modified_content", sa.Text(), nullable=False),
        sa.Column("validation_status", sa.String(length=32), nullable=False),
        sa.Column("validation_results", sa.JSON(), nullable=False),
        sa.Column("execution_result", sa.JSON(), nullable=False),
        sa.Column("rollback_result", sa.JSON(), nullable=False),
        sa.Column("decided_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("decision_reason", sa.Text(), nullable=True),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("applied_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("rolled_back_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["approval_request_id"], ["approval_requests.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["created_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["report_id"], ["investigation_reports.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["task_id"], ["engineering_tasks.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_remediation_requests_project_id", "remediation_requests", ["project_id"], unique=False)
    op.create_index("ix_remediation_requests_task_id", "remediation_requests", ["task_id"], unique=False)
    op.create_index("ix_remediation_requests_report_id", "remediation_requests", ["report_id"], unique=False)
    op.create_index("ix_remediation_requests_approval_request_id", "remediation_requests", ["approval_request_id"], unique=False)
    op.create_index("ix_remediation_requests_created_by_user_id", "remediation_requests", ["created_by_user_id"], unique=False)
    op.create_index("ix_remediation_requests_status", "remediation_requests", ["status"], unique=False)


def downgrade() -> None:
    """Drop remediation_requests table."""
    op.drop_index("ix_remediation_requests_status", table_name="remediation_requests")
    op.drop_index("ix_remediation_requests_created_by_user_id", table_name="remediation_requests")
    op.drop_index("ix_remediation_requests_approval_request_id", table_name="remediation_requests")
    op.drop_index("ix_remediation_requests_report_id", table_name="remediation_requests")
    op.drop_index("ix_remediation_requests_task_id", table_name="remediation_requests")
    op.drop_index("ix_remediation_requests_project_id", table_name="remediation_requests")
    op.drop_table("remediation_requests")
