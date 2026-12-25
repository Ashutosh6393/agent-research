from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agent_research.db.models.research import CitationRow, EvidenceRow, JobRow, PlanRow, ReportRow
from agent_research.db.models.research import SearchRow, SourceRow, UsageRow
from agent_research.research.schemas import Evidence, ExecutionMetadata, ModelUsage, ResearchPlan
from agent_research.research.schemas import ResearchReport, ResearchRequest, SearchResult, Source
from agent_research.research.schemas.planning import PlannedQuery
from agent_research.research.schemas.storage import StoredJob, StoredPlan, StoredReport, StoredSearch

DATA_FORMAT_VERSION = 1


class JobNotFound(LookupError):
    def __init__(self) -> None:
        super().__init__("not_found")


class RecordNotFound(LookupError):
    def __init__(self) -> None:
        super().__init__("not_found")


class InvalidResearchLinks(ValueError):
    pass


def _read_source(row: SourceRow) -> Source:
    return Source.model_validate(row.payload | {
        "extracted_content": row.extracted_content, "content_hash": row.content_hash,
    })


def _read_report(row: ReportRow) -> StoredReport:
    return StoredReport(id=row.id, version=row.version, format_version=row.format_version,
                        data=ResearchReport.model_validate(row.payload))


class ResearchRepository:
    """Work within a session and leave transaction control to the caller."""

    def __init__(self, session: Session, owner_id: UUID, job_id: UUID, *, lock: bool = False):
        statement = select(JobRow).where(JobRow.id == job_id, JobRow.user_id == owner_id)
        if lock:
            statement = statement.with_for_update()
        job = session.scalar(statement)
        if job is None:
            raise JobNotFound()
        self.session = session
        self.job = job

    @staticmethod
    def create_job(session: Session, owner_id: UUID, request: ResearchRequest) -> StoredJob:
        validated = ResearchRequest.model_validate(request)
        row = JobRow(user_id=owner_id, request=validated.model_dump(mode="json"),
                     request_version=DATA_FORMAT_VERSION)
        session.add(row)
        session.flush()
        return ResearchRepository(session, owner_id, row.id).get_job()

    def get_job(self) -> StoredJob:
        job = self.job
        return StoredJob(id=job.id, owner_id=job.user_id, status=job.status, created_at=job.created_at,
                         updated_at=job.updated_at, request=job.request, request_version=job.request_version,
                         execution=job.execution)

    def _active_execution_id(self) -> UUID | None:
        if self.job.status in {"running", "awaiting_approval"} and self.job.execution is not None:
            return ExecutionMetadata.model_validate(self.job.execution).execution_id
        return None

    def save_execution(self, execution: ExecutionMetadata) -> None:
        data = ExecutionMetadata.model_validate(execution)
        self.job.execution = data.model_dump(mode="json")
        self.job.status = data.execution_status
        self.job.updated_at = func.now()
        # Write it now, so the job can be read again in this transaction.
        self.session.flush()

    def save_plan(self, plan: ResearchPlan) -> StoredPlan:
        data = ResearchPlan.model_validate(plan)
        latest = self.session.scalar(select(func.max(PlanRow.version)).where(PlanRow.job_id == self.job.id))
        row = PlanRow(job_id=self.job.id, version=(latest or 0) + 1, payload=data.model_dump(mode="json"))
        self.session.add(row)
        self.session.flush()
        return StoredPlan(id=row.id, version=row.version, data=data)

    def read_plan(self, version: int) -> StoredPlan:
        row = self.session.scalar(select(PlanRow).where(PlanRow.job_id == self.job.id, PlanRow.version == version))
        if row is None:
            raise RecordNotFound()
        return StoredPlan(id=row.id, version=row.version, data=ResearchPlan.model_validate(row.payload))

    def _plan_by_id(self, plan_id: UUID) -> ResearchPlan:
        row = self.session.scalar(select(PlanRow).where(PlanRow.job_id == self.job.id, PlanRow.id == plan_id))
        if row is None:
            raise RecordNotFound()
        return ResearchPlan.model_validate(row.payload)

    def record_search(self, plan_id: UUID, query: PlannedQuery, results: list[SearchResult]) -> StoredSearch:
        plan = self._plan_by_id(plan_id)
        query = PlannedQuery.model_validate(query)
        if query.subquestion_id not in {question.id for question in plan.sub_questions}:
            raise InvalidResearchLinks("Search must point to a subquestion in its plan")
        results = [SearchResult.model_validate(result) for result in results]
        row = SearchRow(plan_id=plan_id, query=query.query, subquestion_id=query.subquestion_id,
                        results=[item.model_dump(mode="json") for item in results])
        self.session.add(row)
        self.session.flush()
        return StoredSearch(id=row.id, query=query, results=results)

    def list_searches(self, plan_id: UUID) -> list[StoredSearch]:
        self._plan_by_id(plan_id)
        rows = self.session.scalars(select(SearchRow).where(SearchRow.plan_id == plan_id).order_by(SearchRow.id))
        return [
            StoredSearch(id=row.id, query=PlannedQuery(query=row.query, subquestion_id=row.subquestion_id),
                         results=[SearchResult.model_validate(result) for result in row.results])
            for row in rows
        ]

    def save_source(self, source: Source) -> Source:
        data = Source.model_validate(source)
        url = str(data.canonical_url)
        existing = self.session.scalar(
            select(SourceRow).where(SourceRow.job_id == self.job.id, SourceRow.canonical_url == url)
        )
        if existing is not None:
            return _read_source(existing)
        self.session.add(SourceRow(id=data.source_id, job_id=self.job.id, canonical_url=url,
                                   extracted_content=data.extracted_content, content_hash=data.content_hash,
                                   payload=data.model_dump(mode="json", exclude={"extracted_content", "content_hash"})))
        self.session.flush()
        return data

    def list_sources(self) -> list[Source]:
        rows = self.session.scalars(select(SourceRow).where(SourceRow.job_id == self.job.id).order_by(SourceRow.id))
        return [_read_source(row) for row in rows]

    def save_evidence(self, plan_id: UUID, sources: list[Source], evidence: list[Evidence]) -> None:
        execution_id = self._active_execution_id()
        plan = self._plan_by_id(plan_id)
        question_ids = {question.id for question in plan.sub_questions}
        saved_sources = {source.source_id: self.save_source(source) for source in sources}
        if len(saved_sources) != len(sources):
            raise InvalidResearchLinks("Source IDs must be unique within the batch")
        supplied = {source.source_id: source for source in sources}
        for item in evidence:
            data = Evidence.model_validate(item)
            if not question_ids.issuperset(data.associated_subquestion_ids):
                raise InvalidResearchLinks("Evidence must point to subquestions in the plan")
            if data.source_id in saved_sources:
                current = saved_sources[data.source_id]
                if supplied[data.source_id].extracted_content != current.extracted_content:
                    raise InvalidResearchLinks("Evidence cannot cite different text at the same source URL")
                data.source_id = current.source_id
            row = self.session.scalar(select(SourceRow.id).where(
                SourceRow.job_id == self.job.id, SourceRow.id == data.source_id,
            ))
            if row is None:
                raise InvalidResearchLinks("Evidence must cite a source from this job")
            self.session.add(EvidenceRow(id=data.evidence_id, job_id=self.job.id, source_id=data.source_id,
                                         execution_id=execution_id,
                                         payload=data.model_dump(mode="json")))

    def list_evidence(self) -> list[Evidence]:
        rows = self.session.scalars(
            select(EvidenceRow).where(EvidenceRow.job_id == self.job.id).order_by(EvidenceRow.id)
        )
        return [Evidence.model_validate(row.payload) for row in rows]

    def update_evidence(self, plan_id: UUID, evidence: list[Evidence]) -> None:
        execution_id = self._active_execution_id()
        plan = self._plan_by_id(plan_id)
        question_ids = {question.id for question in plan.sub_questions}
        for item in evidence:
            data = Evidence.model_validate(item)
            row = self.session.scalar(select(EvidenceRow).where(
                EvidenceRow.id == data.evidence_id, EvidenceRow.job_id == self.job.id,
            ))
            if (row is None or row.execution_id != execution_id or row.source_id != data.source_id
                    or row.payload["content"] != data.content):
                raise InvalidResearchLinks("Evidence updates must keep the original source and excerpt")
            if not question_ids.issuperset(data.associated_subquestion_ids):
                raise InvalidResearchLinks("Evidence must point to subquestions in the plan")
            row.payload = data.model_dump(mode="json")

    def check_report(self, report: ResearchReport) -> set[UUID]:
        """Return the cited evidence IDs, or fail if a link leaves this execution."""
        data = ResearchReport.model_validate(report)
        execution_id = self._active_execution_id()
        citations = {item for claim in data.key_findings for item in claim.evidence_ids}
        citations.update(item for conflict in data.disagreements for side in conflict.viewpoints
                         for item in side.evidence_ids)
        links = dict(self.session.execute(select(EvidenceRow.id, EvidenceRow.source_id).where(
            EvidenceRow.job_id == self.job.id, EvidenceRow.id.in_(citations),
            EvidenceRow.execution_id == execution_id,
        )).tuples().all())
        if links.keys() != citations:
            raise InvalidResearchLinks("Every citation must point to evidence from this execution")
        if set(data.sources) != set(links.values()) or len(set(data.sources)) != len(data.sources):
            raise InvalidResearchLinks("Report sources must match the sources of the cited evidence")
        reading = {item.source_id for item in data.reading}
        if reading and set(self.session.scalars(select(SourceRow.id).where(
                SourceRow.job_id == self.job.id, SourceRow.id.in_(reading)))) != reading:
            raise InvalidResearchLinks("Reading list pages must be sources from this job")
        return citations

    def save_report(self, report: ResearchReport) -> StoredReport:
        data = ResearchReport.model_validate(report)
        citations = self.check_report(data)
        execution_id = self._active_execution_id()
        latest = self.session.scalar(select(func.max(ReportRow.version)).where(ReportRow.job_id == self.job.id))
        full = data.sections or data.reading or any(row.part or row.subquestion_id for row in data.key_findings)
        format_version = 3 if full else 2 if data.disagreements else DATA_FORMAT_VERSION
        payload = data.model_dump(mode="json", exclude={"disagreements"} if format_version == 1 else None)
        row = ReportRow(job_id=self.job.id, version=(latest or 0) + 1, format_version=format_version, payload=payload,
                        execution_id=execution_id)
        self.session.add(row)
        self.session.flush()
        self.session.add_all(CitationRow(job_id=self.job.id, report_id=row.id, evidence_id=item,
                                         execution_id=execution_id) for item in citations)
        return _read_report(row)

    def read_report(self, version: int) -> StoredReport:
        row = self.session.scalar(select(ReportRow).where(ReportRow.job_id == self.job.id, ReportRow.version == version))
        if row is None:
            raise RecordNotFound()
        return _read_report(row)

    def list_reports(self) -> list[StoredReport]:
        rows = self.session.scalars(select(ReportRow).where(ReportRow.job_id == self.job.id).order_by(ReportRow.version))
        return [_read_report(row) for row in rows]

    def record_usage(self, usage: ModelUsage) -> None:
        data = ModelUsage.model_validate(usage)
        self.session.add(UsageRow(job_id=self.job.id, **data.model_dump()))

    def list_usage(self) -> list[ModelUsage]:
        rows = self.session.scalars(select(UsageRow).where(UsageRow.job_id == self.job.id).order_by(UsageRow.id))
        return [ModelUsage(provider=row.provider, model=row.model, attempt=row.attempt, input_tokens=row.input_tokens,
                           output_tokens=row.output_tokens, cost_usd=row.cost_usd) for row in rows]
