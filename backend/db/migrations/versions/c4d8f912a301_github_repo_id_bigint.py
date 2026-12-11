"""github_repo_id_bigint

Revision ID: c4d8f912a301
Revises: a7c9e21b4f08
Create Date: 2026-12-10 22:18:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c4d8f912a301"
down_revision: Union[str, Sequence[str], None] = "a7c9e21b4f08"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("connected_repositories", schema=None) as batch_op:
        batch_op.alter_column(
            "github_repo_id",
            existing_type=sa.Integer(),
            type_=sa.BigInteger(),
            existing_nullable=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("connected_repositories", schema=None) as batch_op:
        batch_op.alter_column(
            "github_repo_id",
            existing_type=sa.BigInteger(),
            type_=sa.Integer(),
            existing_nullable=False,
        )
