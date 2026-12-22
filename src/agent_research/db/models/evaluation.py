from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import DateTime, ForeignKey, Numeric, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from .research import Base, IdRow


class EvaluationRunRow(IdRow, Base):
    __tablename__ = "evaluation_runs"

    owner_id: Mapped[UUID | None]
    job_id: Mapped[UUID | None]
    report_id: Mapped[UUID | None]
    report_version: Mapped[int | None]
    execution_id: Mapped[UUID | None]
    dataset_version: Mapped[str] = mapped_column(String(100))
    evaluator_version: Mapped[str] = mapped_column(String(100))
    prompt_version: Mapped[str] = mapped_column(String(100))
    model_versions: Mapped[dict] = mapped_column(JSONB)
    profile: Mapped[str] = mapped_column(String(10))
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric)
    duration_seconds: Mapped[Decimal | None] = mapped_column(Numeric)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EvaluationResultRow(Base):
    __tablename__ = "evaluation_results"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("evaluation_runs.id"), primary_key=True)
    case_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    metric: Mapped[str] = mapped_column(String(100), primary_key=True)
    result: Mapped[dict] = mapped_column(JSONB)
