import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Literal, cast
from uuid import UUID

from pydantic import TypeAdapter
from sqlalchemy import and_, exists, func, or_, select
from sqlalchemy.orm import Session

from agent_research.agent.state import JsonRecord
from agent_research.db.models.recovery import DeliveryRow, ReviewRow, RunAttemptRow, RunRow, RunStepRow
from agent_research.db.models.research import UserRow
from agent_research.observability.runtime import Observer, TraceLink, observer
from agent_research.research.repositories import JobNotFound, ResearchRepository
from agent_research.research.schemas import ExecutionMetadata, ModelUsage, ResearchReport, ResearchRequest
from agent_research.research.schemas.approval import Decision, DraftReview
from agent_research.research.schemas.storage import StoredReport
from agent_research.research.services.store import ResearchStore

from .errors import FailureCode, ProviderFailure

logger = logging.getLogger(__name__)

Terminal = Literal["completed", "partial", "failed", "timed_out", "canceled", "rejected", "expired"]
APPROVAL_WAIT = timedelta(days=7)
MAX_EDIT_ROUNDS = 3
json_record = TypeAdapter(JsonRecord)
PRIOR_KEY = "question:model:"


class SubmissionConflict(ValueError):
    pass


class ReviewConflict(ValueError):
    """The decision cannot apply to the job as it is now."""


class StaleClaim(ValueError):
    pass


class UncertainAttempt(ValueError):
    pass


class RecoverableInterruption(Exception):
    """A fresh worker can resume this execution."""


@dataclass(frozen=True)
class RunClaim:
    owner_id: UUID
    job_id: UUID
    execution_id: UUID
    generation: int
    deadline: datetime
    trace_context: dict | None = None


@dataclass(frozen=True)
class PriorAttempt:
    """A model attempt made before the job existed. It still counts against the job budget."""

    provider: str
    reserved: Decimal
    usage: ModelUsage | None = None

    @property
    def held(self) -> Decimal:
        return max(self.reserved, (self.usage.cost_usd if self.usage else None) or Decimal(0))


def _read_review(row: ReviewRow) -> DraftReview:
    return DraftReview(version=row.version, report=ResearchReport.model_validate(row.payload),
                       created_at=row.created_at, expires_at=row.expires_at, edits_applied=row.edits_applied,
                       decision=row.decision, notes=row.notes)


def _db_time(session: Session) -> datetime:
    return session.execute(select(func.clock_timestamp())).scalar_one()


class ExecutionJournal:
    """Keep business execution records independent of the dispatch queue."""

    def __init__(self, store: ResearchStore):
        self.store = store

    @contextmanager
    def _recorded(self) -> Iterator[Session]:
        """Commit first. Then log and trace what was saved, so nothing is reported twice or too early."""
        with self.store.sessions.begin() as session:
            yield session
        for name, link, details in session.info.pop("notices", ()):
            if name == "research.decision":
                logger.info("report_decision execution=%s version=%d decision=%s waited_seconds=%d",
                            details["execution_id"], details["draft_version"], details["decision"],
                            details["waited_seconds"])
            parent = Observer.restore_link(link)
            with observer().span(name, parent=parent, root=parent is None, **details):
                pass

    @staticmethod
    def _notice(session: Session, name: str, row: RunRow, **details: object) -> None:
        session.info.setdefault("notices", []).append(
            (name, row.trace_context, {"job_id": row.job_id, "execution_id": row.id, **details}))

    @staticmethod
    def _submitted(session: Session, owner: UUID, key: str, request: ResearchRequest, *, approval: bool = False,
                   recipient: str | None = None) -> UUID | None:
        row = session.scalar(select(RunRow).where(RunRow.owner_id == owner, RunRow.submission_key == key))
        if row is None:
            return None
        if (ResearchRepository(session, owner, row.job_id).get_job().request != request
                or (row.approval_required, row.recipient) != (approval, recipient)):
            raise SubmissionConflict("submission_key_conflict")
        return row.job_id

    def find(self, owner_id: UUID, key: str, request: ResearchRequest, *, approval: bool = False,
             recipient: str | None = None) -> UUID | None:
        validated = self.store.validate_request(request)
        with self.store.sessions() as session:
            return self._submitted(session, owner_id, key, validated, approval=approval, recipient=recipient)

    def submit(self, owner_id: UUID, key: str, request: ResearchRequest, *, trace: TraceLink | None = None,
               prior: Sequence[PriorAttempt] = (), approval: bool = False, recipient: str | None = None) -> UUID:
        if not key.strip() or len(key) > 128:
            raise ValueError("Invalid submission key")
        approval = approval or recipient is not None
        validated = self.store.validate_request(request)
        with observer().span("db.submit"), self.store.sessions.begin() as session:
            # Concurrent submissions for one owner must agree on the job ID.
            if session.scalar(select(UserRow.id).where(UserRow.id == owner_id).with_for_update()) is None:
                raise JobNotFound()
            saved = self._submitted(session, owner_id, key, validated, approval=approval, recipient=recipient)
            if saved is not None:
                return saved
            job = ResearchRepository.create_job(session, owner_id, validated)
            run = RunRow(job_id=job.id, owner_id=owner_id, submission_key=key,
                         approval_required=approval, recipient=recipient,
                         trace_context=trace.model_dump() if trace is not None else None)
            session.add(run)
            if prior:
                session.flush()
                repo = ResearchRepository(session, owner_id, job.id)
                for number, attempt in enumerate(prior, 1):
                    usage = attempt.usage
                    result = ({"usage": usage.model_dump(mode="json")} if usage is not None
                              else {"failure": FailureCode.UNKNOWN.value})
                    session.add(RunAttemptRow(run_id=run.id, operation_key=f"{PRIOR_KEY}{number}",
                                              provider=attempt.provider, reserved=attempt.reserved,
                                              actual=usage.cost_usd if usage is not None else None, result=result))
                    if usage is not None:
                        repo.record_usage(usage)
            return job.id

    def prior_attempts(self, claim: RunClaim) -> list[PriorAttempt]:
        with self.store.sessions.begin() as session:
            row, _ = self._check(session, claim)
            saved = session.scalars(select(RunAttemptRow).where(
                RunAttemptRow.run_id == row.id, RunAttemptRow.operation_key.startswith(PRIOR_KEY),
            ).order_by(RunAttemptRow.operation_key))
            return [PriorAttempt(item.provider, item.reserved,
                                 ModelUsage.model_validate(item.result["usage"])
                                 if item.result and "usage" in item.result else None) for item in saved]

    def _row(self, session: Session, owner: UUID, job: UUID) -> RunRow:
        row = session.scalar(select(RunRow).where(RunRow.owner_id == owner, RunRow.job_id == job).with_for_update())
        if row is None:
            raise JobNotFound()
        return row

    def claim_next(self, *, lease: timedelta = timedelta(seconds=60)) -> RunClaim | None:
        if lease <= timedelta(0):
            raise ValueError("Claim lease must be positive")
        while True:
            with observer().span("db.claim"), self._recorded() as session:
                now = _db_time(session)
                row = session.scalar(select(RunRow).where(
                    RunRow.terminal.is_(False),
                    or_(and_(RunRow.waiting.is_(False),
                             or_(RunRow.lease_until.is_(None), RunRow.lease_until <= now)),
                        and_(RunRow.waiting.is_(True), exists().where(
                            ReviewRow.run_id == RunRow.id, ReviewRow.decision.is_(None),
                            ReviewRow.expires_at <= now))),
                ).order_by(RunRow.lease_until.asc().nulls_first(), RunRow.job_id).limit(1).with_for_update(skip_locked=True))
                if row is None:
                    return None
                claim = self._claim_row(session, row, now, lease)
                if claim is not None:
                    return claim

    def claim(self, owner: UUID, job: UUID, *, lease: timedelta = timedelta(seconds=30)) -> RunClaim | None:
        if lease <= timedelta(0):
            raise ValueError("Claim lease must be positive")
        with self._recorded() as session:
            row = self._row(session, owner, job)
            now = _db_time(session)
            return self._claim_row(session, row, now, lease)

    def _claim_row(self, session: Session, row: RunRow, now: datetime, lease: timedelta) -> RunClaim | None:
        if row.terminal or (row.lease_until is not None and row.lease_until > now):
            return None
        repo = ResearchRepository(session, row.owner_id, row.job_id, lock=True)
        if row.waiting:
            self._expire(session, row, repo, now)
            return None
        if row.resume_seconds is not None:
            # Time spent waiting for the owner does not count.
            row.deadline, row.resume_seconds = now + timedelta(seconds=row.resume_seconds), None
        deadline = row.deadline
        if deadline is None:
            settings = self.store.settings
            deadline = now + timedelta(seconds=settings.run_timeout_seconds if settings else 180)
            row.deadline = deadline
            repo.save_execution(ExecutionMetadata(execution_id=row.id, started_at=now, execution_status="running"))
        if row.cancel_requested or deadline <= now:
            if not row.cancel_requested and self._latest_review(session, row) is not None:
                self._pause(session, row, repo, now, None, None, None)
                return None
            self._finish(row, repo, now, "canceled" if row.cancel_requested else "timed_out", None)
            return None
        row.generation += 1
        row.lease_until = min(now + lease, deadline)
        return RunClaim(row.owner_id, row.job_id, row.id, row.generation, deadline, row.trace_context)

    def remember_trace(self, claim: RunClaim, trace: TraceLink) -> None:
        with self.store.sessions.begin() as session:
            row, _ = self._check(session, claim)
            if row.trace_context is None:
                row.trace_context = trace.model_dump()

    def is_terminal(self, owner: UUID, job: UUID) -> bool:
        with self.store.sessions.begin() as session:
            return self._row(session, owner, job).terminal

    def _check(self, session: Session, claim: RunClaim, *, allow_terminal: bool = False) -> tuple[RunRow, datetime]:
        row = self._row(session, claim.owner_id, claim.job_id)
        now = _db_time(session)
        if row.id != claim.execution_id or row.generation != claim.generation:
            raise StaleClaim("stale_claim")
        if row.terminal and allow_terminal:
            return row, now
        if row.terminal or row.lease_until is None or row.lease_until <= now:
            raise StaleClaim("stale_claim")
        return row, now

    def renew(self, claim: RunClaim, *, lease: timedelta = timedelta(seconds=30), stage: str | None = None) -> bool:
        if lease <= timedelta(0):
            raise ValueError("Claim lease must be positive")
        with self.store.sessions.begin() as session:
            row, now = self._check(session, claim)
            if row.cancel_requested:
                return False
            row.lease_until = min(now + lease, claim.deadline)
            if stage is not None:
                row.current_stage = stage
            return True

    def checkpoint_access(self, session: Session, claim: RunClaim) -> None:
        self._check(session, claim)

    def cancel(self, owner: UUID, job: UUID) -> None:
        with self._recorded() as session:
            row = self._row(session, owner, job)
            if row.waiting:
                self._decided(session, row, "cancel")
                self._finish(row, ResearchRepository(session, owner, job, lock=True), _db_time(session), "canceled", None)
            elif not row.terminal:
                row.cancel_requested = True
            else:
                delivery = session.get(DeliveryRow, row.id, with_for_update=True)
                if delivery is not None and delivery.status == "pending":
                    delivery.status, delivery.updated_at = "canceled", _db_time(session)

    def read_step(self, claim: RunClaim, key: str) -> JsonRecord | None:
        with self.store.sessions.begin() as session:
            row, _ = self._check(session, claim)
            step = session.get(RunStepRow, (row.id, key))
            return json_record.validate_python(step.result) if step is not None else None

    def save_step(self, claim: RunClaim, key: str, result: JsonRecord) -> None:
        with self.store.sessions.begin() as session:
            row, _ = self._check(session, claim)
            self._require_active(row, "worker")
            step = session.get(RunStepRow, (row.id, key))
            if step is None:
                session.add(RunStepRow(run_id=row.id, step_key=key, result=json_record.validate_python(result)))
            elif step.result != result:
                raise ValueError("Saved step cannot be changed")

    def commit_step(self, claim: RunClaim, key: str,
                    write: Callable[[ResearchRepository], JsonRecord]) -> JsonRecord:
        """Save a business write and its replay receipt in the same transaction."""
        with self.store.sessions.begin() as session:
            row, _ = self._check(session, claim)
            self._require_active(row, "worker")
            previous = session.get(RunStepRow, (row.id, key))
            if previous is not None:
                return json_record.validate_python(previous.result)
            repo = ResearchRepository(session, claim.owner_id, claim.job_id, lock=True)
            result = json_record.validate_python(write(repo))
            session.add(RunStepRow(run_id=row.id, step_key=key, result=result))
            return result

    def reserve(self, claim: RunClaim, key: str, amount: Decimal, *, provider: str) -> JsonRecord | None:
        with self.store.sessions.begin() as session:
            row, _ = self._check(session, claim)
            self._require_active(row, provider)
            attempt = session.get(RunAttemptRow, (row.id, key))
            if attempt is not None:
                if attempt.result is None or attempt.provider != provider:
                    raise UncertainAttempt("model_attempt_uncertain")
                return json_record.validate_python(attempt.result)
            request = ResearchRepository(session, claim.owner_id, claim.job_id).get_job().request
            total = session.scalar(select(func.sum(func.greatest(RunAttemptRow.reserved, RunAttemptRow.actual)))
                                   .where(RunAttemptRow.run_id == row.id)) or Decimal(0)
            if request is None or not amount.is_finite() or amount <= 0 or total + amount > request.max_budget_usd:
                raise ProviderFailure(FailureCode.BUDGET, operation="model", provider=provider)
            session.add(RunAttemptRow(run_id=row.id, operation_key=key, provider=provider, reserved=amount))
            return None

    def complete_attempt(self, claim: RunClaim, key: str, result: JsonRecord, *, actual: Decimal | None) -> None:
        if actual is not None and (not actual.is_finite() or actual < 0):
            raise ValueError("Invalid model cost")
        with self.store.sessions.begin() as session:
            row, _ = self._check(session, claim)
            attempt = session.get(RunAttemptRow, (row.id, key))
            if attempt is None:
                raise ValueError("The model attempt was not reserved")
            if attempt.result is not None:
                if attempt.result != result or attempt.actual != actual:
                    raise ValueError("Saved attempt cannot be changed")
                return
            attempt.result = json_record.validate_python(result)
            attempt.actual = actual

    def attempt_count(self, claim: RunClaim) -> int:
        with self.store.sessions.begin() as session:
            self._check(session, claim)
            return session.scalar(select(func.count()).select_from(RunAttemptRow)
                                  .where(RunAttemptRow.run_id == claim.execution_id)) or 0

    @staticmethod
    def _require_active(row: RunRow, provider: str) -> None:
        if row.cancel_requested:
            raise ProviderFailure(FailureCode.CANCELLED, operation="model", provider=provider)

    def finish(self, claim: RunClaim, status: Terminal, report: ResearchReport | None) -> StoredReport | None:
        return self.finish_with_metadata(claim, status, report, None)

    def finish_with_metadata(self, claim: RunClaim, status: Terminal, report: ResearchReport | None,
                             metadata: ExecutionMetadata | None) -> StoredReport | None:
        with observer().span("db.finish"), self.store.sessions.begin() as session:
            row, now = self._check(session, claim, allow_terminal=True)
            repo = ResearchRepository(session, claim.owner_id, claim.job_id, lock=True)
            if row.terminal:
                return repo.read_report(row.report_version) if row.report_version is not None else None
            return self._finish(row, repo, now, "canceled" if row.cancel_requested else status, report, metadata)

    @staticmethod
    def _finish(row: RunRow, repo: ResearchRepository, now: datetime,
                status: Terminal, report: ResearchReport | None,
                metadata: ExecutionMetadata | None = None) -> StoredReport | None:
        execution = metadata or repo.get_job().execution
        if execution is None or execution.execution_id != row.id:
            raise ValueError("Execution was not started")
        saved = repo.save_report(report) if report is not None and status in {"completed", "partial"} else None
        repo.save_execution(execution.model_copy(update={"execution_status": status, "completed_at": now}))
        row.terminal = True
        row.report_version = saved.version if saved is not None else None
        row.lease_until = None
        row.waiting = False
        return saved

    @staticmethod
    def _latest_review(session: Session, row: RunRow) -> ReviewRow | None:
        return session.scalar(select(ReviewRow).where(ReviewRow.run_id == row.id)
                              .order_by(ReviewRow.version.desc()).limit(1))

    def _decided(self, session: Session, row: RunRow, decision: str, notes: str | None = None) -> ReviewRow:
        review = self._latest_review(session, row)
        if review is None or review.decision is not None:
            raise ValueError("The run has no open draft")
        now = _db_time(session)
        review.decision, review.notes, review.decided_at = decision, notes, now
        self._notice(session, "research.decision", row, draft_version=review.version, decision=decision,
                     waited_seconds=max(0, int((now - review.created_at).total_seconds())))
        return review

    def _expire(self, session: Session, row: RunRow, repo: ResearchRepository, now: datetime) -> bool:
        review = self._latest_review(session, row)
        if review is None or review.expires_at > now:
            return False
        self._decided(session, row, "expire")
        self._finish(row, repo, now, "expired", None)
        return True

    def _pause(self, session: Session, row: RunRow, repo: ResearchRepository, now: datetime, status: Terminal | None,
               report: ResearchReport | None, metadata: ExecutionMetadata | None) -> None:
        previous = self._latest_review(session, row)
        execution = metadata or repo.get_job().execution
        if execution is None or row.deadline is None:
            raise ValueError("Execution was not started")
        if report is not None and status is not None:
            repo.check_report(report)
            payload, outcome = report.model_dump(mode="json"), status
        elif previous is not None:
            # The edit did not work, so its owner gets the earlier draft back.
            payload, outcome = previous.payload, previous.outcome
            saved = repo.get_job().execution
            execution = execution.model_copy(update={"quality_counts": saved.quality_counts if saved else None})
        else:
            raise ValueError("There is no draft to review")
        version = previous.version + 1 if previous else 1
        self._notice(session, "research.pause", row, draft_version=version)
        session.add(ReviewRow(
            run_id=row.id, version=version, payload=payload, outcome=outcome,
            edits_applied=report is not None if previous else None, created_at=now, expires_at=now + APPROVAL_WAIT,
        ))
        row.waiting, row.lease_until = True, None
        row.resume_seconds = max(0, int((row.deadline - now).total_seconds()))
        repo.save_execution(execution.model_copy(update={"execution_status": "awaiting_approval", "completed_at": None}))

    def pause(self, claim: RunClaim, status: Terminal | None, report: ResearchReport | None,
              metadata: ExecutionMetadata) -> bool:
        """Save a draft and give up the claim in one step. Without a report, offer the earlier draft again."""
        with observer().span("db.finish"), self._recorded() as session:
            row, now = self._check(session, claim)
            repo = ResearchRepository(session, claim.owner_id, claim.job_id, lock=True)
            if row.cancel_requested:
                self._finish(row, repo, now, "canceled", None, metadata)
                return False
            self._pause(session, row, repo, now, status, report, metadata)
            return True

    def approval(self, claim: RunClaim) -> tuple[bool, DraftReview | None]:
        """Say whether this run needs approval, and which edit it is working on."""
        with self.store.sessions.begin() as session:
            row, _ = self._check(session, claim)
            review = self._latest_review(session, row)
            return row.approval_required, _read_review(review) if review is not None else None

    def latest_draft(self, owner: UUID, job: UUID) -> DraftReview | None:
        with self.store.sessions() as session:
            review = session.scalar(select(ReviewRow).join(RunRow, RunRow.id == ReviewRow.run_id).where(
                RunRow.owner_id == owner, RunRow.job_id == job).order_by(ReviewRow.version.desc()).limit(1))
            return _read_review(review) if review is not None else None

    def decide(self, owner: UUID, job: UUID, version: int, decision: Decision, notes: str | None = None) -> None:
        with self._recorded() as session:
            problem = self._decide(session, self._row(session, owner, job), version, decision, notes)
        # An expired wait is saved first, then reported.
        if problem is not None:
            raise ReviewConflict(problem)

    def _decide(self, session: Session, row: RunRow, version: int, decision: Decision, notes: str | None) -> str | None:
        latest = self._latest_review(session, row)
        if latest is None:
            return "not_awaiting_approval"
        target = session.get(ReviewRow, (row.id, version))
        if target is not None and (target.decision, target.notes) == (decision, notes):
            return None
        if target is None or target.version != latest.version:
            return "stale_draft"
        if target.decision is not None:
            return {"cancel": "not_awaiting_approval", "expire": "approval_expired"}.get(
                target.decision, "review_already_decided")
        repo = ResearchRepository(session, row.owner_id, row.job_id, lock=True)
        now = _db_time(session)
        if self._expire(session, row, repo, now):
            return "approval_expired"
        if decision == "request_edits":
            # Every version after the first came from an edit.
            if target.version > MAX_EDIT_ROUNDS or not row.resume_seconds:
                return "edit_limit"
            execution = repo.get_job().execution
            if execution is None:
                raise ValueError("Execution was not started")
            self._decided(session, row, decision, notes)
            repo.save_execution(execution.model_copy(update={"execution_status": "running"}))
            row.waiting, row.current_stage = False, "synthesize"
            return None
        self._decided(session, row, decision)
        if decision == "reject":
            self._finish(row, repo, now, "rejected", None)
            return None
        saved = self._finish(row, repo, now, cast(Terminal, target.outcome), ResearchReport.model_validate(target.payload))
        if row.recipient is not None and saved is not None:
            session.add(DeliveryRow(run_id=row.id, report_version=saved.version, recipient=row.recipient,
                                    status="pending", updated_at=now))
        return None
