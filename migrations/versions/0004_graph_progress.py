"""Index the PostgreSQL queue and save LangGraph progress."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0004_graph_progress"
down_revision = "0003_research_recovery"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_research_runs_pending", "research_runs", ["lease_until", "job_id"],
                    postgresql_where=sa.text("NOT terminal"))
    op.create_table(
        "graph_checkpoints",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("namespace", sa.Text(), primary_key=True),
        sa.Column("checkpoint_id", sa.Text(), primary_key=True),
        sa.Column("parent_id", sa.Text()),
        sa.Column("encoding", sa.Text(), nullable=False),
        sa.Column("payload", sa.LargeBinary(), nullable=False),
        sa.Column("details", JSONB(), nullable=False),
    )
    op.create_table(
        "graph_checkpoint_writes",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("namespace", sa.Text(), primary_key=True),
        sa.Column("checkpoint_id", sa.Text(), primary_key=True),
        sa.Column("task_id", sa.Text(), primary_key=True),
        sa.Column("position", sa.Integer(), primary_key=True),
        sa.Column("task_path", sa.Text(), nullable=False),
        sa.Column("channel", sa.Text(), nullable=False),
        sa.Column("encoding", sa.Text(), nullable=False),
        sa.Column("payload", sa.LargeBinary(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("graph_checkpoint_writes")
    op.drop_table("graph_checkpoints")
    op.drop_index("ix_research_runs_pending", table_name="research_runs")
