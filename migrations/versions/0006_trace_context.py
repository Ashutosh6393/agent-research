"""Keep a minimal trace parent with each queued execution."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0006_trace_context"
down_revision = "0005_citation_execution"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("research_runs", sa.Column("trace_context", JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("research_runs", "trace_context")
