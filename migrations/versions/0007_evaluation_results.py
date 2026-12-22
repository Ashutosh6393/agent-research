"""Save owned quality evaluation results and version details."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0007_evaluation_results"
down_revision = "0006_trace_context"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_unique_constraint("uq_eval_job_owner", "research_jobs", ["id", "user_id"])
    op.create_table(
        "evaluation_runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("owner_id", sa.Uuid()),
        sa.Column("job_id", sa.Uuid()),
        sa.Column("report_id", sa.Uuid()),
        sa.Column("report_version", sa.Integer()),
        sa.Column("execution_id", sa.Uuid()),
        sa.Column("execution_scope", sa.Text(),
                  sa.Computed("COALESCE(execution_id::text, 'legacy')", persisted=True)),
        sa.Column("dataset_version", sa.String(100), nullable=False),
        sa.Column("evaluator_version", sa.String(100), nullable=False),
        sa.Column("prompt_version", sa.String(100), nullable=False),
        sa.Column("model_versions", JSONB(), nullable=False),
        sa.Column("profile", sa.String(10), nullable=False),
        sa.Column("cost_usd", sa.Numeric()),
        sa.Column("duration_seconds", sa.Numeric()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(["job_id", "owner_id"], ["research_jobs.id", "research_jobs.user_id"],
                                name="fk_evaluation_job_owner", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["job_id", "report_id", "execution_scope"],
            ["research_reports.job_id", "research_reports.id", "research_reports.execution_scope"],
            name="fk_evaluation_report", ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "(job_id IS NULL AND owner_id IS NULL AND report_id IS NULL "
            "AND execution_id IS NULL AND report_version IS NULL) OR "
            "(job_id IS NOT NULL AND owner_id IS NOT NULL AND report_id IS NOT NULL "
            "AND execution_id IS NOT NULL AND report_version IS NOT NULL)",
            name="ck_evaluation_scope",
        ),
    )
    op.create_index("ix_eval_owner_created", "evaluation_runs", ["owner_id", "created_at"])
    op.create_table(
        "evaluation_results",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("evaluation_runs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("case_id", sa.String(100), primary_key=True),
        sa.Column("metric", sa.String(100), primary_key=True),
        sa.Column("result", JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("evaluation_results")
    op.drop_table("evaluation_runs")
    op.drop_constraint("uq_eval_job_owner", "research_jobs", type_="unique")
