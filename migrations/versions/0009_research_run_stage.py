"""Save the current worker stage for status reads."""

import sqlalchemy as sa
from alembic import op

revision = "0009_research_run_stage"
down_revision = "0008_oidc_identities"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("research_runs", sa.Column("current_stage", sa.String(20), nullable=True))


def downgrade() -> None:
    op.drop_column("research_runs", "current_stage")
