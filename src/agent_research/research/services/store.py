from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, load_only, sessionmaker

from agent_research.config import Settings
from agent_research.db.models.recovery import DeliveryRow, ReviewRow, RunAttemptRow, RunRow
from agent_research.db.models.research import JobRow
from agent_research.research.repositories import JobNotFound, ResearchRepository
from agent_research.research.schemas import Evidence, ExecutionMetadata, ModelUsage, ResearchPlan
from agent_research.research.schemas import ResearchReport, ResearchRequest, SearchResult, Source
from agent_research.research.schemas.planning import PlannedQuery
from agent_research.research.schemas.storage import StoredJob, StoredPlan, StoredReport, StoredSearch


class RunNotAvailable(ValueError):
    pass


class ResearchStore:
    def __init__(self, sessions: sessionmaker[Session], *, settings: Settings | None = None):
        self.sessions = sessions
        self.settings = settings

    @contextmanager
    def _owned(self, owner_id: UUID, job_id: UUID, *, write: bool = False) -> Iterator[ResearchRepository]:
        with self.sessions.begin() as session:
            # Lock the job for writes so concurrent saves agree on versions and source IDs.
            yield ResearchRepository(session, owner_id, job_id, lock=write)

    def validate_request(self, request: ResearchRequest) -> ResearchRequest:
        if self.settings is not None:
            request = ResearchRequest.model_validate(request, context={
                "max_query_length": self.settings.max_query_length,
                "max_iterations": self.settings.max_iterations,
                "max_budget_usd": self.settings.max_budget_usd,
            })
        return ResearchRequest.model_validate(request)

    def create_job(self, owner_id: UUID, request: ResearchRequest) -> StoredJob:
        with self.sessions.begin() as session:
            return ResearchRepository.create_job(session, owner_id, self.validate_request(request))

    def get_job(self, owner_id: UUID, job_id: UUID) -> StoredJob:
        with self._owned(owner_id, job_id) as repo:
            return repo.get_job()

    def get_job_status(self, owner_id: UUID, job_id: UUID) -> tuple[JobRow, str | None, dict]:
        statement = select(JobRow, RunRow.current_stage, RunRow.id, RunRow.approval_required).outerjoin(RunRow, RunRow.job_id == JobRow.id).where(
            JobRow.user_id == owner_id, JobRow.id == job_id,
        ).options(load_only(JobRow.id, JobRow.status, JobRow.created_at, JobRow.updated_at, JobRow.request))
        with self.sessions() as session:
            result = session.execute(statement).one_or_none()
            if result is None:
                raise JobNotFound()
            job, stage, run_id, approval_required = result
            extra: dict = {}
            if approval_required:
                review = session.execute(select(ReviewRow.version, ReviewRow.expires_at, ReviewRow.decision).where(
                    ReviewRow.run_id == run_id).order_by(ReviewRow.version.desc()).limit(1)).one_or_none()
                if review is not None:
                    extra["review"] = {"draft_version": review.version, "expires_at": review.expires_at,
                                       "decision": review.decision}
                delivery = session.scalar(select(DeliveryRow.status).where(DeliveryRow.run_id == run_id))
                if delivery is not None:
                    extra["delivery"] = {"status": delivery}
            return job, stage, extra

    def list_jobs(self, owner_id: UUID, *, offset: int, limit: int, status: str | None,
                  created_from: datetime | None, created_before: datetime | None) -> list[JobRow]:
        statement = select(JobRow).where(JobRow.user_id == owner_id).options(
            load_only(JobRow.id, JobRow.status, JobRow.created_at, JobRow.updated_at, JobRow.request),
        )
        if status is not None:
            statement = statement.where(JobRow.status == status)
        if created_from is not None:
            statement = statement.where(JobRow.created_at >= created_from)
        if created_before is not None:
            statement = statement.where(JobRow.created_at < created_before)
        with self.sessions() as session:
            return list(session.scalars(statement.order_by(JobRow.created_at.desc(), JobRow.id.desc())
                                        .offset(offset).limit(limit)))

    def model_costs(self, owner_id: UUID, job_ids: Sequence[UUID]) -> dict[UUID, dict]:
        """Add up the saved model attempts of the owner's jobs. A job without one is left out."""
        actual = RunAttemptRow.actual
        statement = (select(RunRow.job_id, func.sum(actual), func.count(), func.count(actual))
                     .join(RunAttemptRow, RunAttemptRow.run_id == RunRow.id)
                     .where(RunRow.owner_id == owner_id, RunRow.job_id.in_(job_ids)).group_by(RunRow.job_id))
        with self.sessions() as session:
            return {job: {"usd": format(cost if cost is not None else 0, "f"), "calls": calls, "unpriced_calls": calls - priced}
                    for job, cost, calls, priced in session.execute(statement)}

    def start_run(self, owner_id: UUID, job_id: UUID, execution: ExecutionMetadata) -> None:
        with self._owned(owner_id, job_id, write=True) as repo:
            job = repo.get_job()
            if job.status != "queued" or job.request is None:
                raise RunNotAvailable("job_not_available")
            repo.save_execution(execution)

    def finish_run(self, owner_id: UUID, job_id: UUID, execution: ExecutionMetadata,
                   report: ResearchReport | None) -> StoredReport | None:
        with self._owned(owner_id, job_id, write=True) as repo:
            job = repo.get_job()
            if job.status != "running" or job.execution is None or job.execution.execution_id != execution.execution_id:
                raise RunNotAvailable("job_not_available")
            stored = repo.save_report(report) if report is not None else None
            repo.save_execution(execution)
            return stored

    def save_execution(self, owner_id: UUID, job_id: UUID, execution: ExecutionMetadata) -> None:
        with self._owned(owner_id, job_id, write=True) as repo:
            repo.save_execution(execution)

    def save_plan(self, owner_id: UUID, job_id: UUID, plan: ResearchPlan) -> StoredPlan:
        with self._owned(owner_id, job_id, write=True) as repo:
            return repo.save_plan(plan)

    def read_plan(self, owner_id: UUID, job_id: UUID, version: int) -> StoredPlan:
        with self._owned(owner_id, job_id) as repo:
            return repo.read_plan(version)

    def record_search(self, owner_id: UUID, job_id: UUID, plan_id: UUID, query: PlannedQuery,
                      results: list[SearchResult]) -> StoredSearch:
        with self._owned(owner_id, job_id, write=True) as repo:
            return repo.record_search(plan_id, query, results)

    def list_searches(self, owner_id: UUID, job_id: UUID, plan_id: UUID) -> list[StoredSearch]:
        with self._owned(owner_id, job_id) as repo:
            return repo.list_searches(plan_id)

    def save_source(self, owner_id: UUID, job_id: UUID, source: Source) -> Source:
        with self._owned(owner_id, job_id, write=True) as repo:
            return repo.save_source(source)

    def list_sources(self, owner_id: UUID, job_id: UUID) -> list[Source]:
        with self._owned(owner_id, job_id) as repo:
            return repo.list_sources()

    def save_evidence(self, owner_id: UUID, job_id: UUID, plan_id: UUID,
                      sources: list[Source], evidence: list[Evidence]) -> None:
        with self._owned(owner_id, job_id, write=True) as repo:
            repo.save_evidence(plan_id, sources, evidence)

    def list_evidence(self, owner_id: UUID, job_id: UUID) -> list[Evidence]:
        with self._owned(owner_id, job_id) as repo:
            return repo.list_evidence()

    def update_evidence(self, owner_id: UUID, job_id: UUID, plan_id: UUID, evidence: list[Evidence]) -> None:
        with self._owned(owner_id, job_id, write=True) as repo:
            repo.update_evidence(plan_id, evidence)

    def save_report(self, owner_id: UUID, job_id: UUID, report: ResearchReport) -> StoredReport:
        with self._owned(owner_id, job_id, write=True) as repo:
            return repo.save_report(report)

    def read_report(self, owner_id: UUID, job_id: UUID, version: int) -> StoredReport:
        with self._owned(owner_id, job_id) as repo:
            return repo.read_report(version)

    def list_reports(self, owner_id: UUID, job_id: UUID) -> list[StoredReport]:
        with self._owned(owner_id, job_id) as repo:
            return repo.list_reports()

    def record_usage(self, owner_id: UUID, job_id: UUID, usage: ModelUsage) -> None:
        with self._owned(owner_id, job_id, write=True) as repo:
            repo.record_usage(usage)

    def list_usage(self, owner_id: UUID, job_id: UUID) -> list[ModelUsage]:
        with self._owned(owner_id, job_id) as repo:
            return repo.list_usage()
