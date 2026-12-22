from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import BigInteger, DateTime, ForeignKey, ForeignKeyConstraint, Index, Numeric, String, Text
from sqlalchemy import UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class IdRow:
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)


class Timestamped:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class UserRow(IdRow, Timestamped, Base):
    __tablename__ = "users"


class OIDCIdentityRow(Base):
    __tablename__ = "oidc_identities"

    issuer: Mapped[str] = mapped_column(String(512), primary_key=True)
    subject: Mapped[str] = mapped_column(String(255), primary_key=True)
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))


class JobRow(IdRow, Timestamped, Base):
    __tablename__ = "research_jobs"
    __table_args__ = (Index("ix_research_jobs_user_created", "user_id", "created_at"),)

    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id", name="fk_research_jobs_user_id"))
    status: Mapped[str] = mapped_column(String(20), server_default="queued")
    request: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    request_version: Mapped[int | None]
    execution: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))


class JobChild(IdRow):
    job_id: Mapped[UUID] = mapped_column(ForeignKey("research_jobs.id", ondelete="CASCADE"))


class Snapshot:
    payload: Mapped[dict] = mapped_column(JSONB)


class PlanRow(JobChild, Snapshot, Base):
    __tablename__ = "research_plans"
    __table_args__ = (UniqueConstraint("job_id", "version", name="uq_plan_job_version"),)
    version: Mapped[int]


class SearchRow(IdRow, Base):
    __tablename__ = "search_queries"
    plan_id: Mapped[UUID] = mapped_column(ForeignKey("research_plans.id", ondelete="CASCADE"), index=True)
    subquestion_id: Mapped[str] = mapped_column(Text)
    query: Mapped[str] = mapped_column(Text)
    results: Mapped[list[dict]] = mapped_column(JSONB)


class SourceRow(JobChild, Snapshot, Base):
    __tablename__ = "sources"
    __table_args__ = (
        UniqueConstraint("job_id", "id", name="uq_source_job_id"),
        UniqueConstraint("job_id", "canonical_url", name="uq_source_job_url"),
    )
    canonical_url: Mapped[str] = mapped_column(Text)
    extracted_content: Mapped[str | None] = mapped_column(Text)
    content_hash: Mapped[str | None] = mapped_column(Text)


class EvidenceRow(JobChild, Snapshot, Base):
    __tablename__ = "evidence"
    __table_args__ = (
        ForeignKeyConstraint(["job_id", "source_id"], ["sources.job_id", "sources.id"],
                             name="fk_evidence_job_source", ondelete="CASCADE"),
        UniqueConstraint("job_id", "id", name="uq_evidence_job_id"),
        Index("ix_evidence_job_source", "job_id", "source_id"),
    )
    source_id: Mapped[UUID]
    execution_id: Mapped[UUID | None]


class ReportRow(JobChild, Snapshot, Base):
    __tablename__ = "research_reports"
    __table_args__ = (
        UniqueConstraint("job_id", "id", name="uq_report_job_id"),
        UniqueConstraint("job_id", "version", name="uq_report_job_version"),
    )
    version: Mapped[int]
    format_version: Mapped[int]
    execution_id: Mapped[UUID | None]


class CitationRow(Base):
    __tablename__ = "report_citations"
    __table_args__ = (
        ForeignKeyConstraint(["job_id", "report_id"], ["research_reports.job_id", "research_reports.id"],
                             name="fk_citation_job_report", ondelete="CASCADE"),
        ForeignKeyConstraint(["job_id", "evidence_id"], ["evidence.job_id", "evidence.id"],
                             name="fk_citation_job_evidence"),
        Index("ix_report_citations_job_evidence", "job_id", "evidence_id"),
    )
    report_id: Mapped[UUID] = mapped_column(primary_key=True)
    evidence_id: Mapped[UUID] = mapped_column(primary_key=True)
    job_id: Mapped[UUID]
    execution_id: Mapped[UUID | None]


class UsageRow(JobChild, Base):
    __tablename__ = "llm_usage"
    __table_args__ = (Index("ix_llm_usage_job_id", "job_id"),)

    provider: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    attempt: Mapped[int]
    input_tokens: Mapped[int | None] = mapped_column(BigInteger)
    output_tokens: Mapped[int | None] = mapped_column(BigInteger)
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric)
