from collections import defaultdict
from decimal import Decimal

from opentelemetry.metrics import Observation
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from agent_research.db.models.recovery import DeliveryRow, ReviewRow, RunAttemptRow, RunRow
from agent_research.db.models.research import JobRow
from agent_research.research.schemas import ExecutionMetadata, ModelUsage

from .runtime import PROVIDERS, Observer


class ProviderMetrics(BaseModel):
    known_cost_usd: str = "0"
    unknown_cost_attempts: int = 0
    attempts: int = 0


class ResearchMetrics(BaseModel):
    completed: int = 0
    partial: int = 0
    failed: int = 0
    canceled: int = 0
    timed_out: int = 0
    rejected: int = 0
    expired: int = 0
    average_seconds: float | None = None
    known_cost_usd: str = "0"
    unknown_cost_attempts: int = 0
    known_input_tokens: int = 0
    known_output_tokens: int = 0
    unknown_token_attempts: int = 0
    model_attempts: int = 0
    search_attempts: int = 0
    extraction_attempts: int = 0
    retry_count: int = 0
    fallback_count: int = 0
    search_successes: int = 0
    extraction_successes: int = 0
    covered_questions: int = 0
    expected_questions: int = 0
    valid_citations: int = 0
    checked_citations: int = 0
    unsupported_findings: int = 0
    research_actions: int = 0
    report_revisions: int = 0
    waiting_for_approval: int = 0
    average_wait_seconds: float | None = None
    decisions_approved: int = 0
    decisions_edits: int = 0
    decisions_rejected: int = 0
    decisions_canceled: int = 0
    decisions_expired: int = 0
    deliveries_pending: int = 0
    deliveries_sending: int = 0
    deliveries_sent: int = 0
    deliveries_failed: int = 0
    deliveries_held: int = 0
    deliveries_canceled: int = 0
    by_provider: dict[str, ProviderMetrics] = Field(default_factory=dict)


DECISION_FIELDS = {"approve": "decisions_approved", "request_edits": "decisions_edits", "reject": "decisions_rejected",
                   "cancel": "decisions_canceled", "expire": "decisions_expired"}


def _count_reviews(session: Session, result: ResearchMetrics) -> None:
    waited, decided = 0.0, 0
    for decision, count, seconds in session.execute(select(
        ReviewRow.decision, func.count(), func.sum(func.extract("epoch", ReviewRow.decided_at - ReviewRow.created_at)),
    ).group_by(ReviewRow.decision)):
        if decision is None:
            result.waiting_for_approval = count
        else:
            setattr(result, DECISION_FIELDS[decision], count)
            waited, decided = waited + float(seconds), decided + count
    result.average_wait_seconds = waited / decided if decided else None
    for status, count in session.execute(select(DeliveryRow.status, func.count()).group_by(DeliveryRow.status)):
        setattr(result, f"deliveries_{status}", count)


def read_research_metrics(sessions: sessionmaker[Session]) -> ResearchMetrics:
    result = ResearchMetrics()
    seconds = []
    known_cost = Decimal(0)
    provider_costs: dict[str, Decimal] = defaultdict(Decimal)
    with sessions() as session:
        executions = session.execute(select(JobRow.execution, RunRow.approval_required).join(RunRow, RunRow.job_id == JobRow.id).where(
            RunRow.terminal.is_(True), JobRow.execution.is_not(None),
        ))
        for value, approval_required in executions:
            run = ExecutionMetadata.model_validate(value)
            status = run.execution_status
            if status != "running":
                setattr(result, status, getattr(result, status) + 1)
            # Time spent waiting for a person says nothing about the speed of research.
            if run.completed_at is not None and not approval_required:
                seconds.append((run.completed_at - run.started_at).total_seconds())
            result.search_attempts += run.search_count
            result.extraction_attempts += run.extraction_count
            result.retry_count += run.retry_count
            result.research_actions += run.action_count or 0
            result.report_revisions += run.revision_count or 0
            result.fallback_count += run.fallback_count
            result.search_successes += run.search_successes or 0
            result.extraction_successes += run.extraction_successes or 0
            if run.quality_counts is not None:
                quality = run.quality_counts
                result.covered_questions += quality.covered_questions
                result.expected_questions += quality.expected_questions
                result.valid_citations += quality.valid_citations
                result.checked_citations += quality.checked_citations
                result.unsupported_findings += quality.unsupported_findings
        for provider, cost, raw_usage in session.execute(
            select(RunAttemptRow.provider, RunAttemptRow.actual, RunAttemptRow.result["usage"]),
        ):
            label = provider if provider in PROVIDERS else "other"
            bucket = result.by_provider.setdefault(label, ProviderMetrics())
            bucket.attempts += 1
            result.model_attempts += 1
            if cost is None:
                result.unknown_cost_attempts += 1
                bucket.unknown_cost_attempts += 1
            else:
                known_cost += cost
                provider_costs[label] += cost
            usage = ModelUsage.model_validate(raw_usage) if raw_usage is not None else None
            if usage is None or usage.input_tokens is None or usage.output_tokens is None:
                result.unknown_token_attempts += 1
            if usage is not None:
                result.known_input_tokens += usage.input_tokens or 0
                result.known_output_tokens += usage.output_tokens or 0
        _count_reviews(session, result)
    result.known_cost_usd = format(known_cost.normalize(), "f")
    for label, bucket in result.by_provider.items():
        bucket.known_cost_usd = format(provider_costs[label].normalize(), "f")
    result.average_seconds = sum(seconds) / len(seconds) if seconds else None
    return result


def register_research_metrics(recorder: Observer, sessions: sessionmaker[Session]) -> None:
    if recorder.meter_provider is None or recorder.metrics_registered:
        return
    recorder.metrics_registered = True
    meter = recorder.meter_provider.get_meter("agent-research")

    def values(_options):
        try:
            data = read_research_metrics(sessions)
        except Exception:
            return []
        totals = [Observation(float(value), {"measurement": name})
                  for name, value in data.model_dump(exclude={"by_provider"}).items() if value is not None]
        return totals + [
            Observation(float(value), {"measurement": name, "provider": provider})
            for provider, bucket in data.by_provider.items() for name, value in bucket.model_dump().items()
        ]

    # These measurements are snapshots of durable rows, not counts of emitted log events.
    meter.create_observable_gauge("agent_research.durable_snapshot", callbacks=[values])
