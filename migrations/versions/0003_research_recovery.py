"""Add durable research execution records."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0003_research_recovery"
down_revision = "0002_research_data"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "research_runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("job_id", sa.Uuid(), sa.ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("owner_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("submission_key", sa.String(128), nullable=False),
        sa.Column("generation", sa.Integer(), nullable=False),
        sa.Column("lease_until", sa.DateTime(timezone=True)),
        sa.Column("deadline", sa.DateTime(timezone=True)),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("terminal", sa.Boolean(), nullable=False),
        sa.Column("report_version", sa.Integer()),
        sa.UniqueConstraint("owner_id", "submission_key", name="uq_research_run_submission"),
    )
    op.create_table(
        "research_run_steps",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("step_key", sa.String(200), primary_key=True),
        sa.Column("result", JSONB(), nullable=False),
    )
    op.create_table(
        "research_run_attempts",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("operation_key", sa.String(200), primary_key=True),
        sa.Column("provider", sa.String(64), nullable=False),
        sa.Column("reserved", sa.Numeric(), nullable=False),
        sa.Column("actual", sa.Numeric()),
        sa.Column("result", JSONB()),
    )
    op.create_table(
        "provider_breakers",
        sa.Column("provider", sa.String(64), primary_key=True),
        sa.Column("failures", sa.Integer(), nullable=False),
        sa.Column("resume_at", sa.DateTime(timezone=True)),
        sa.Column("probe_until", sa.DateTime(timezone=True)),
    )


def downgrade() -> None:
    op.drop_table("provider_breakers")
    op.drop_table("research_run_attempts")
    op.drop_table("research_run_steps")
    op.drop_table("research_runs")
