"""Keep report citations within one execution."""

from alembic import op
import sqlalchemy as sa

revision = "0005_citation_execution"
down_revision = "0004_graph_progress"
branch_labels = None
depends_on = None

TABLES = ("evidence", "research_reports", "report_citations")


def upgrade() -> None:
    for table in TABLES:
        op.add_column(table, sa.Column("execution_id", sa.Uuid(), nullable=True))
        op.add_column(table, sa.Column(
            "execution_scope", sa.Text(),
            sa.Computed("COALESCE(execution_id::text, 'legacy')", persisted=True),
        ))
    op.create_unique_constraint("uq_evidence_execution_scope", "evidence", ["job_id", "id", "execution_scope"])
    op.create_unique_constraint("uq_report_execution_scope", "research_reports", ["job_id", "id", "execution_scope"])
    op.create_foreign_key("fk_execution_report", "report_citations", "research_reports",
                          ["job_id", "report_id", "execution_scope"], ["job_id", "id", "execution_scope"],
                          ondelete="CASCADE")
    op.create_foreign_key("fk_execution_evidence", "report_citations", "evidence",
                          ["job_id", "evidence_id", "execution_scope"], ["job_id", "id", "execution_scope"])


def downgrade() -> None:
    op.drop_constraint("fk_execution_evidence", "report_citations", type_="foreignkey")
    op.drop_constraint("fk_execution_report", "report_citations", type_="foreignkey")
    op.drop_constraint("uq_report_execution_scope", "research_reports", type_="unique")
    op.drop_constraint("uq_evidence_execution_scope", "evidence", type_="unique")
    for table in reversed(TABLES):
        op.drop_column(table, "execution_scope")
        op.drop_column(table, "execution_id")
