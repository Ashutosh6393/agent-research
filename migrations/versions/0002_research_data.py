"""Store research requests, evidence, reports, and usage."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002_research_data"
down_revision = "0001_foundation"
branch_labels = None
depends_on = None


def job_id():
    return sa.Column("job_id", sa.Uuid(), sa.ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False)


def primary_id():
    return sa.Column("id", sa.Uuid(), primary_key=True)


def version():
    return sa.Column("version", sa.Integer(), nullable=False)


def snapshot():
    return sa.Column("payload", JSONB(), nullable=False)


def upgrade() -> None:
    op.add_column("research_jobs", sa.Column("request", JSONB(), nullable=True))
    op.add_column("research_jobs", sa.Column("request_version", sa.Integer(), nullable=True))
    op.add_column("research_jobs", sa.Column("execution", JSONB(), nullable=True))
    op.create_table(
        "research_plans", primary_id(), job_id(), version(), snapshot(),
        sa.UniqueConstraint("job_id", "version", name="uq_plan_job_version"),
    )
    op.create_table(
        "search_queries", primary_id(),
        sa.Column("plan_id", sa.Uuid(), sa.ForeignKey("research_plans.id", ondelete="CASCADE"), nullable=False),
        sa.Column("subquestion_id", sa.Text(), nullable=False),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("results", JSONB(), nullable=False),
    )
    op.create_index("ix_search_queries_plan_id", "search_queries", ["plan_id"])
    op.create_table(
        "sources", primary_id(), job_id(), sa.Column("canonical_url", sa.Text(), nullable=False),
        sa.Column("extracted_content", sa.Text(), nullable=True),
        sa.Column("content_hash", sa.Text(), nullable=True), snapshot(),
        sa.UniqueConstraint("job_id", "id", name="uq_source_job_id"),
        sa.UniqueConstraint("job_id", "canonical_url", name="uq_source_job_url"),
    )
    op.create_table(
        "evidence", primary_id(), job_id(), sa.Column("source_id", sa.Uuid(), nullable=False), snapshot(),
        sa.ForeignKeyConstraint(["job_id", "source_id"], ["sources.job_id", "sources.id"],
                                name="fk_evidence_job_source", ondelete="CASCADE"),
        sa.UniqueConstraint("job_id", "id", name="uq_evidence_job_id"),
    )
    op.create_index("ix_evidence_job_source", "evidence", ["job_id", "source_id"])
    op.create_table(
        "research_reports", primary_id(), job_id(), version(), snapshot(),
        sa.Column("format_version", sa.Integer(), nullable=False),
        sa.UniqueConstraint("job_id", "id", name="uq_report_job_id"),
        sa.UniqueConstraint("job_id", "version", name="uq_report_job_version"),
    )
    op.create_table(
        "report_citations",
        sa.Column("report_id", sa.Uuid(), primary_key=True),
        sa.Column("evidence_id", sa.Uuid(), primary_key=True),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(["job_id", "report_id"], ["research_reports.job_id", "research_reports.id"],
                                name="fk_citation_job_report", ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["job_id", "evidence_id"], ["evidence.job_id", "evidence.id"],
                                name="fk_citation_job_evidence"),
    )
    op.create_index("ix_report_citations_job_evidence", "report_citations", ["job_id", "evidence_id"])
    op.create_table(
        "llm_usage", primary_id(), job_id(),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("attempt", sa.Integer(), nullable=False),
        sa.Column("input_tokens", sa.BigInteger(), nullable=True),
        sa.Column("output_tokens", sa.BigInteger(), nullable=True),
        sa.Column("cost_usd", sa.Numeric(), nullable=True),
    )
    op.create_index("ix_llm_usage_job_id", "llm_usage", ["job_id"])


def downgrade() -> None:
    for table in ("llm_usage", "report_citations", "research_reports", "evidence",
                  "sources", "search_queries", "research_plans"):
        op.drop_table(table)
    for column in ("execution", "request_version", "request"):
        op.drop_column("research_jobs", column)
