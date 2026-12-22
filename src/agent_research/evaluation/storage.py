from decimal import Decimal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from agent_research.db.models.evaluation import EvaluationResultRow, EvaluationRunRow
from agent_research.db.models.recovery import RunAttemptRow
from agent_research.db.models.research import CitationRow, EvidenceRow, JobRow, ReportRow, SourceRow
from agent_research.research.repositories import JobNotFound, RecordNotFound
from agent_research.research.schemas import Evidence, ExecutionMetadata, ResearchReport, Source
from agent_research.research.schemas.common import ResearchData, Timestamp

from .dataset import EvaluationDataset
from .results import ScoreResult
from .runner import EVALUATOR_VERSION, CaseResult, EvaluationSuite, evaluate_report


class StoredEvaluation(ResearchData):
    id: UUID
    owner_id: UUID | None
    job_id: UUID | None
    report_id: UUID | None
    report_version: int | None
    execution_id: UUID | None
    dataset_version: str
    evaluator_version: str
    prompt_version: str
    model_versions: dict[str, str]
    profile: str
    cost_usd: Decimal | None
    duration_seconds: Decimal | None
    created_at: Timestamp
    cases: list[CaseResult]


class EvaluationStore:
    def __init__(self, sessions: sessionmaker[Session]):
        self.sessions = sessions

    def evaluate_saved_report(self, owner_id: UUID, job_id: UUID, version: int, dataset: EvaluationDataset,
                              case_id: str, *, prompt_version: str) -> StoredEvaluation:
        case = next((item for item in dataset.cases if item.id == case_id), None)
        if case is None:
            raise ValueError("evaluation_case_not_found")
        with self.sessions.begin() as session:
            job = session.scalar(select(JobRow).where(JobRow.id == job_id, JobRow.user_id == owner_id))
            if job is None:
                raise JobNotFound()
            report = session.scalar(select(ReportRow).where(ReportRow.job_id == job_id, ReportRow.version == version))
            if report is None or report.execution_id is None:
                raise RecordNotFound()
            execution_id = report.execution_id
            evidence_rows = session.scalars(select(EvidenceRow).join(
                CitationRow, (CitationRow.evidence_id == EvidenceRow.id) & (CitationRow.job_id == EvidenceRow.job_id),
            ).where(EvidenceRow.job_id == job_id, EvidenceRow.execution_id == execution_id,
                    CitationRow.report_id == report.id, CitationRow.execution_id == execution_id))
            evidence = [Evidence.model_validate(item.payload) for item in evidence_rows]
            source_ids = {item.source_id for item in evidence}
            sources = [Source.model_validate(item.payload | {"extracted_content": item.extracted_content,
                                                              "content_hash": item.content_hash})
                       for item in session.scalars(select(SourceRow).where(
                           SourceRow.job_id == job_id, SourceRow.id.in_(source_ids),
                       ))]
            metadata = ExecutionMetadata.model_validate(job.execution) if job.execution is not None else None
            if metadata is not None and metadata.execution_id != execution_id:
                metadata = None
            costs = session.scalars(select(RunAttemptRow.actual).where(RunAttemptRow.run_id == execution_id)).all()
            known = [cost for cost in costs if cost is not None]
            cost_usd = sum(known, Decimal(0)) if costs and len(known) == len(costs) else None
            duration = None
            if metadata is not None and metadata.completed_at is not None:
                duration = Decimal(str((metadata.completed_at - metadata.started_at).total_seconds()))
            row = EvaluationRunRow(
                owner_id=owner_id, job_id=job_id, report_id=report.id, report_version=version,
                execution_id=execution_id, dataset_version=dataset.version, evaluator_version=EVALUATOR_VERSION,
                prompt_version=prompt_version, model_versions=metadata.model_versions if metadata else {},
                profile="saved", cost_usd=cost_usd, duration_seconds=duration,
            )
            scores = evaluate_report(case, ResearchReport.model_validate(report.payload), evidence, sources)
            return self._save(session, row, [CaseResult(case_id=case_id, metrics=scores)])

    def save_fixture_suite(self, suite: EvaluationSuite) -> StoredEvaluation:
        row = EvaluationRunRow(dataset_version=suite.dataset_version, evaluator_version=suite.evaluator_version,
                               prompt_version=suite.prompt_version, model_versions={"fixture": suite.model_version},
                               profile=suite.profile)
        with self.sessions.begin() as session:
            return self._save(session, row, suite.cases)

    def get(self, owner_id: UUID, run_id: UUID) -> StoredEvaluation:
        with self.sessions() as session:
            row = session.scalar(select(EvaluationRunRow).where(
                EvaluationRunRow.id == run_id, EvaluationRunRow.owner_id == owner_id,
            ))
            if row is None:
                raise JobNotFound()
            return self._read(session, row)

    def get_fixture_suite(self, run_id: UUID) -> StoredEvaluation:
        with self.sessions() as session:
            row = session.scalar(select(EvaluationRunRow).where(
                EvaluationRunRow.id == run_id, EvaluationRunRow.owner_id.is_(None),
            ))
            if row is None:
                raise RecordNotFound()
            return self._read(session, row)

    @staticmethod
    def _read(session: Session, row: EvaluationRunRow) -> StoredEvaluation:
        metrics: dict[str, dict[str, ScoreResult]] = {}
        for item in session.scalars(select(EvaluationResultRow).where(EvaluationResultRow.run_id == row.id)
                                    .order_by(EvaluationResultRow.case_id, EvaluationResultRow.metric)):
            metrics.setdefault(item.case_id, {})[item.metric] = ScoreResult.model_validate(item.result)
        return EvaluationStore._view(row, [CaseResult(case_id=key, metrics=value) for key, value in metrics.items()])

    @staticmethod
    def _save(session: Session, row: EvaluationRunRow, cases: list[CaseResult]) -> StoredEvaluation:
        session.add(row)
        session.flush()
        session.add_all(EvaluationResultRow(run_id=row.id, case_id=case.case_id, metric=metric,
                                            result=value.model_dump(mode="json"))
                        for case in cases for metric, value in case.metrics.items())
        return EvaluationStore._view(row, cases)

    @staticmethod
    def _view(row: EvaluationRunRow, cases: list[CaseResult]) -> StoredEvaluation:
        return StoredEvaluation(
            id=row.id, owner_id=row.owner_id, job_id=row.job_id, report_id=row.report_id,
            report_version=row.report_version, execution_id=row.execution_id, dataset_version=row.dataset_version,
            evaluator_version=row.evaluator_version, prompt_version=row.prompt_version, model_versions=row.model_versions,
            profile=row.profile, cost_usd=row.cost_usd, duration_seconds=row.duration_seconds, created_at=row.created_at,
            cases=cases,
        )
