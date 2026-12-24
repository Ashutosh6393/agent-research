from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import DateTime, ForeignKey, LargeBinary, Numeric, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from .research import Base, IdRow


class RunRow(IdRow, Base):
    __tablename__ = "research_runs"
    __table_args__ = (UniqueConstraint("owner_id", "submission_key", name="uq_research_run_submission"),)

    job_id: Mapped[UUID] = mapped_column(ForeignKey("research_jobs.id", ondelete="CASCADE"), unique=True)
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"))
    submission_key: Mapped[str] = mapped_column(String(128))
    generation: Mapped[int] = mapped_column(default=0)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deadline: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    cancel_requested: Mapped[bool] = mapped_column(default=False)
    terminal: Mapped[bool] = mapped_column(default=False)
    report_version: Mapped[int | None]
    trace_context: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    current_stage: Mapped[str | None] = mapped_column(String(20))
    approval_required: Mapped[bool] = mapped_column(default=False)
    waiting: Mapped[bool] = mapped_column(default=False)
    recipient: Mapped[str | None] = mapped_column(String(254))
    resume_seconds: Mapped[int | None]


class ReviewRow(Base):
    __tablename__ = "report_reviews"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True)
    version: Mapped[int] = mapped_column(primary_key=True)
    payload: Mapped[dict] = mapped_column(JSONB)
    outcome: Mapped[str] = mapped_column(String(20))
    edits_applied: Mapped[bool | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    decision: Mapped[str | None] = mapped_column(String(20))
    notes: Mapped[str | None] = mapped_column(Text)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DeliveryRow(Base):
    __tablename__ = "report_deliveries"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True)
    report_version: Mapped[int]
    recipient: Mapped[str] = mapped_column(String(254))
    status: Mapped[str] = mapped_column(String(20))
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    receipt: Mapped[str | None] = mapped_column(String(200))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class RunStepRow(Base):
    __tablename__ = "research_run_steps"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True)
    step_key: Mapped[str] = mapped_column(String(200), primary_key=True)
    result: Mapped[dict] = mapped_column(JSONB)


class RunAttemptRow(Base):
    __tablename__ = "research_run_attempts"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True)
    operation_key: Mapped[str] = mapped_column(String(200), primary_key=True)
    provider: Mapped[str] = mapped_column(String(64))
    reserved: Mapped[Decimal] = mapped_column(Numeric)
    actual: Mapped[Decimal | None] = mapped_column(Numeric)
    result: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))


class BreakerRow(Base):
    __tablename__ = "provider_breakers"

    provider: Mapped[str] = mapped_column(String(64), primary_key=True)
    failures: Mapped[int] = mapped_column(default=0)
    resume_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    probe_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class CheckpointRow(Base):
    __tablename__ = "graph_checkpoints"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True)
    namespace: Mapped[str] = mapped_column(Text, primary_key=True)
    checkpoint_id: Mapped[str] = mapped_column(Text, primary_key=True)
    parent_id: Mapped[str | None] = mapped_column(Text)
    encoding: Mapped[str] = mapped_column(Text)
    payload: Mapped[bytes] = mapped_column(LargeBinary)
    details: Mapped[dict] = mapped_column(JSONB)


class CheckpointWriteRow(Base):
    __tablename__ = "graph_checkpoint_writes"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("research_runs.id", ondelete="CASCADE"), primary_key=True)
    namespace: Mapped[str] = mapped_column(Text, primary_key=True)
    checkpoint_id: Mapped[str] = mapped_column(Text, primary_key=True)
    task_id: Mapped[str] = mapped_column(Text, primary_key=True)
    position: Mapped[int] = mapped_column(primary_key=True)
    task_path: Mapped[str] = mapped_column(Text)
    channel: Mapped[str] = mapped_column(Text)
    encoding: Mapped[str] = mapped_column(Text)
    payload: Mapped[bytes] = mapped_column(LargeBinary)
