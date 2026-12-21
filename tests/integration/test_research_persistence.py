import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from psycopg.errors import ForeignKeyViolation
from pydantic import ValidationError
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateSchema, DropSchema

from agent_research.db.session import schema_is_ready


@pytest.fixture
def database():
    address = os.environ.get("AGENT_RESEARCH_TEST_DATABASE_URL")
    if not address:
        pytest.skip("Set the URL for a dedicated local PostgreSQL test database")
    url = make_url(address)
    assert url.host in {"127.0.0.1", "localhost", "::1"}
    assert url.database == "agent_research_test"
    name = f"phase2_{uuid4().hex}"
    admin = create_engine(url)
    with admin.begin() as connection:
        connection.execute(CreateSchema(name))
    engine = create_engine(url.update_query_dict({"options": f"-csearch_path={name}"}))
    try:
        yield engine, name
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(name, cascade=True))
        admin.dispose()


def migrate(engine, revision, *, downgrade=False):
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        if downgrade:
            command.downgrade(config, revision)
        else:
            command.upgrade(config, revision)


def test_phase2_migration_preserves_foundation_job(database):
    engine, name = database
    owner, job = uuid4(), uuid4()
    migrate(engine, "0001_foundation")
    with engine.begin() as connection:
        connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": owner})
        connection.execute(text("INSERT INTO research_jobs (id,user_id) VALUES (:id,:owner)"),
                           {"id": job, "owner": owner})

    migrate(engine, "head")
    assert schema_is_ready(engine)
    assert {"research_plans", "search_queries", "sources", "evidence", "research_reports",
            "report_citations", "llm_usage"} <= set(inspect(engine).get_table_names(schema=name))
    with engine.connect() as connection:
        row = connection.execute(text("SELECT id,user_id,status,request FROM research_jobs")).one()
        assert tuple(row) == (job, owner, "queued", None)

    migrate(engine, "0001_foundation", downgrade=True)
    assert not schema_is_ready(engine)
    assert "sources" not in inspect(engine).get_table_names(schema=name)
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT user_id FROM research_jobs")) == owner


@pytest.fixture
def research_database(database):
    engine, _ = database
    migrate(engine, "head")
    owners = (uuid4(), uuid4())
    with engine.begin() as connection:
        connection.execute(text("INSERT INTO users (id) VALUES (:id)"), [{"id": owner} for owner in owners])
    return engine, owners


def fixtures():
    from agent_research.research.schemas import Evidence, ResearchClaim, ResearchPlan, ResearchReport, Source

    plan = ResearchPlan.model_validate({
        "objective": "Check the rail opening",
        "sub_questions": [{"id": "q1", "question": "When did service begin?"}],
        "search_queries": [{"subquestion_id": "q1", "query": "rail opening notice"}],
    })
    source = Source(canonical_url="https://example.org/rail", title="Rail notice",
                    retrieval_timestamp=datetime.now(timezone.utc), extraction_status="success",
                    extracted_content="Service opened on Monday.", content_hash="local-fixture")
    evidence = Evidence(source_id=source.source_id, content="Service opened on Monday.",
                        associated_subquestion_ids=["q1"])
    report = ResearchReport(title="Rail opening", executive_summary="Service began on Monday.",
                            methodology="Read the railway notice.",
                            key_findings=[ResearchClaim(statement="Service began on Monday.",
                                                        evidence_ids=[evidence.evidence_id], confidence=0.9)],
                            sources=[source.source_id], conclusion="The railway notice gives an opening day.")
    return plan, source, evidence, report


def test_repository_round_trips_owned_job(research_database):
    from agent_research.db.session import create_session_factory
    from agent_research.research.repositories import JobNotFound
    from agent_research.research.schemas import ExecutionMetadata, ModelUsage, ResearchRequest, SearchResult
    from agent_research.research.services import ResearchStore

    engine, (owner, stranger) = research_database
    service = ResearchStore(create_session_factory(engine))
    request = ResearchRequest(query="Rail opening")
    job = service.create_job(owner, request)
    plan, source, evidence, report = fixtures()
    saved_plan = service.save_plan(owner, job.id, plan)
    result = SearchResult(title=source.title, url=source.canonical_url, snippet="Opened Monday",
                          provider="fixture", retrieved_at=source.retrieval_timestamp)
    service.record_search(owner, job.id, saved_plan.id, plan.search_queries[0], [result])
    service.save_evidence(owner, job.id, saved_plan.id, [source], [evidence])
    saved_report = service.save_report(owner, job.id, report)
    usage = ModelUsage(provider="fixture", model="fixed", attempt=1, cost_usd=Decimal("0.012345"))
    service.record_usage(owner, job.id, usage)
    execution = ExecutionMetadata(execution_id=uuid4(), started_at=source.retrieval_timestamp,
                                  completed_at=source.retrieval_timestamp, execution_status="completed")
    service.save_execution(owner, job.id, execution)

    reader = ResearchStore(create_session_factory(engine))
    loaded_job = reader.get_job(owner, job.id)
    assert loaded_job.request == request and loaded_job.request_version == 1
    assert loaded_job.execution == execution
    assert reader.read_plan(owner, job.id, 1).data == plan
    assert reader.list_searches(owner, job.id, saved_plan.id)[0].results == [result]
    assert reader.list_sources(owner, job.id) == [source]
    assert reader.list_evidence(owner, job.id) == [evidence]
    assert reader.read_report(owner, job.id, 1) == saved_report
    assert saved_report.data == report and saved_report.format_version == 1
    assert reader.list_usage(owner, job.id) == [usage]
    for operation in [
        lambda: reader.get_job(stranger, job.id),
        lambda: reader.list_reports(stranger, job.id),
        lambda: reader.list_evidence(stranger, job.id),
        lambda: reader.record_usage(stranger, job.id, usage),
        lambda: reader.save_report(stranger, job.id, report),
    ]:
        with pytest.raises(JobNotFound, match="not_found"):
            operation()


def test_cross_job_citation_rolls_back_report_write(research_database):
    from agent_research.db.session import create_session_factory
    from agent_research.research.repositories import InvalidResearchLinks
    from agent_research.research.schemas import ResearchRequest
    from agent_research.research.services import ResearchStore

    engine, (owner, _) = research_database
    service = ResearchStore(create_session_factory(engine))
    job_a = service.create_job(owner, ResearchRequest(query="A")).id
    job_b = service.create_job(owner, ResearchRequest(query="B")).id
    plan_a, source_a, evidence_a, report_a = fixtures()
    plan_b, source_b, evidence_b, report_b = fixtures()
    saved_a = service.save_plan(owner, job_a, plan_a)
    saved_b = service.save_plan(owner, job_b, plan_b)
    service.save_evidence(owner, job_a, saved_a.id, [source_a], [evidence_a])
    service.save_evidence(owner, job_b, saved_b.id, [source_b], [evidence_b])

    with pytest.raises(InvalidResearchLinks):
        service.save_report(owner, job_a, report_b)
    with pytest.raises(InvalidResearchLinks):
        service.save_report(owner, job_a, report_a.model_copy(update={"sources": [source_b.source_id]}))
    assert service.list_reports(owner, job_a) == []
    stored = service.save_report(owner, job_a, report_a)
    with pytest.raises(IntegrityError) as error, engine.begin() as connection:
        connection.execute(
            text("INSERT INTO report_citations (job_id,report_id,evidence_id) VALUES (:job,:report,:evidence)"),
            {"job": job_a, "report": stored.id, "evidence": evidence_b.evidence_id},
        )
    assert cast(ForeignKeyViolation, error.value.orig).diag.constraint_name == "fk_citation_job_evidence"
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM report_citations")) == 1

    extra = source_a.model_copy(update={"source_id": uuid4(), "canonical_url": "https://example.org/new"})
    with pytest.raises(InvalidResearchLinks):
        service.save_evidence(owner, job_a, saved_a.id, [extra], [evidence_b])
    assert service.list_sources(owner, job_a) == [source_a]


def test_duplicate_source_and_report_versions(research_database):
    from agent_research.db.session import create_session_factory
    from agent_research.research.schemas import ResearchRequest
    from agent_research.research.services import ResearchStore

    engine, (owner, _) = research_database
    service = ResearchStore(create_session_factory(engine))
    job = service.create_job(owner, ResearchRequest(query="rail")).id
    plan, source, evidence, report = fixtures()
    saved_plan = service.save_plan(owner, job, plan)
    service.save_evidence(owner, job, saved_plan.id, [source], [evidence])

    duplicate = source.model_copy(update={"source_id": uuid4(), "extracted_content": "Different text"})
    assert service.save_source(owner, job, duplicate) == source
    assert service.list_sources(owner, job) == [source]

    first = service.save_report(owner, job, report)
    revised = report.model_copy(update={"title": "Updated rail opening"})
    with ThreadPoolExecutor(max_workers=2) as workers:
        saved = list(workers.map(lambda _: service.save_report(owner, job, revised), range(2)))
    assert first.version == 1 and {item.version for item in saved} == {2, 3}
    assert service.read_report(owner, job, 1) == first
    assert [item.version for item in service.list_reports(owner, job)] == [1, 2, 3]


def test_database_citation_failure_rolls_back_report_version(research_database):
    from agent_research.db.session import create_session_factory
    from agent_research.research.schemas import ResearchRequest
    from agent_research.research.services import ResearchStore

    engine, (owner, _) = research_database
    service = ResearchStore(create_session_factory(engine))
    job = service.create_job(owner, ResearchRequest(query="rail")).id
    plan, source, evidence, report = fixtures()
    stored = service.save_plan(owner, job, plan)
    service.save_evidence(owner, job, stored.id, [source], [evidence])
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE report_citations ADD CONSTRAINT reject_test_citation CHECK (false)"))

    with pytest.raises(IntegrityError):
        service.save_report(owner, job, report)
    assert service.list_reports(owner, job) == []
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE report_citations DROP CONSTRAINT reject_test_citation"))
    assert service.save_report(owner, job, report).version == 1


def test_store_checks_deployment_limits_before_creating_a_job(research_database):
    from agent_research.config import Settings
    from agent_research.db.session import create_session_factory
    from agent_research.research.schemas import ResearchRequest
    from agent_research.research.services import ResearchStore

    engine, (owner, _) = research_database
    service = ResearchStore(create_session_factory(engine), settings=Settings(_env_file=None, max_iterations=1))
    with pytest.raises(ValidationError) as error:
        service.create_job(owner, ResearchRequest(query="rail"))
    assert error.value.errors()[0]["loc"] == ("max_iterations",)
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM research_jobs")) == 0
    assert service.create_job(owner, ResearchRequest(query="rail", max_iterations=1)).request is not None
