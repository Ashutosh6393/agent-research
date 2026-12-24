"""Save report drafts, the owner's decisions, and one delivery per run."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0010_report_approval"
down_revision = "0009_research_run_stage"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("research_runs", sa.Column("approval_required", sa.Boolean(), nullable=False,
                                             server_default=sa.false()))
    op.add_column("research_runs", sa.Column("waiting", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("research_runs", sa.Column("recipient", sa.String(254)))
    op.add_column("research_runs", sa.Column("resume_seconds", sa.Integer()))
    op.create_table(
        "report_reviews",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("version", sa.Integer(), primary_key=True),
        sa.Column("payload", JSONB(), nullable=False),
        sa.Column("outcome", sa.String(20), nullable=False),
        sa.Column("edits_applied", sa.Boolean()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("decision", sa.String(20)),
        sa.Column("notes", sa.Text()),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "report_deliveries",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("report_version", sa.Integer(), nullable=False),
        sa.Column("recipient", sa.String(254), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("lease_until", sa.DateTime(timezone=True)),
        sa.Column("receipt", sa.String(200)),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("report_deliveries")
    op.drop_table("report_reviews")
    for column in ("resume_seconds", "recipient", "waiting", "approval_required"):
        op.drop_column("research_runs", column)
