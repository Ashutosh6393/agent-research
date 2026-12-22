from datetime import datetime, timezone
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from agent_research.config import Settings
from agent_research.main import create_app
from agent_research.reliability.journal import ExecutionJournal
from agent_research.research.repositories import InvalidResearchLinks
from agent_research.research.schemas import Evidence, ResearchClaim, ResearchPlan, ResearchReport, ResearchRequest, Source
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]


def test_research_job_owner_comes_from_authenticated_caller(owned_store):
    from agent_research.guardrails.rate_limit import LocalSubmissionLimit

    engine, store, owner, _ = owned_store
    stranger = uuid4()
    with engine.begin() as connection:
        connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": stranger})
    settings = Settings(_env_file=None)
    app = create_app(settings=settings, research_store=store,
                     authenticate={"first": owner, "second": stranger}.get, submission_limit=LocalSubmissionLimit())
    first = {"Authorization": "Bearer first", "Idempotency-Key": "example"}
    second = {"Authorization": "Bearer second"}
    with TestClient(app) as client:
        assert client.post("/research/jobs", json={"query": "rail"}, headers={"Idempotency-Key": "x"}).status_code == 401
        assert client.post("/research/jobs", json={"query": "rail", "user_id": str(stranger)}, headers=first).status_code == 422
        response = client.post("/research/jobs", json={"query": "rail"}, headers=first)
        assert response.status_code == 202
        job = response.json()["job_id"]
        assert client.get(f"/research/jobs/{job}", headers=first).json()["status"] == "queued"
        for method, suffix in [("GET", ""), ("GET", "/report"), ("POST", "/cancel")]:
            assert client.request(method, f"/research/jobs/{job}{suffix}", headers=second).status_code == 404
            assert client.request(method, f"/research/jobs/{uuid4()}{suffix}", headers=second).status_code == 404


def test_failed_rate_limiter_cannot_enqueue_a_job(owned_store):
    _, store, owner, _ = owned_store

    class MissingLimit:
        def check(self, key):
            raise ConnectionError("private fixture details")

    app = create_app(settings=Settings(_env_file=None), research_store=store, authenticate=lambda _: owner,
                     submission_limit=MissingLimit())
    with TestClient(app) as client:
        response = client.post("/research/jobs", json={"query": "rail"},
                               headers={"Authorization": "Bearer fixture", "Idempotency-Key": "limiter-down"})
    assert response.status_code == 503 and "private fixture details" not in response.text
    assert ExecutionJournal(store).claim_next() is None


def test_redis_rate_limit_runs_at_the_public_submission_route(owned_store):
    _, store, owner, _ = owned_store

    def evaluate(script, keys, key, limit, seconds):
        assert keys == 1 and key.endswith(str(owner))
        assert limit == 3 and seconds == 60
        return 25

    app = create_app(settings=Settings(_env_file=None, submission_limit_per_minute=3), research_store=store,
                     authenticate=lambda _: owner, redis_eval=evaluate)
    with TestClient(app) as client:
        response = client.post("/api/v1/research", json={"query": "rail"},
                               headers={"Authorization": "Bearer fixture", "Idempotency-Key": "limited"})
    assert response.status_code == 429 and response.headers["Retry-After"] == "25"
    assert ExecutionJournal(store).claim_next() is None


def test_same_job_citation_from_another_execution_cannot_publish(owned_store):
    engine, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    job = journal.submit(owner, "citation-scope", ResearchRequest(query="Rail notice"))
    plan = store.save_plan(owner, job, ResearchPlan.model_validate({
        "objective": "Check rail notice", "sub_questions": [{"id": "date", "question": "When?"}],
        "search_queries": [],
    }))
    source = Source.model_validate({
        "title": "Rail notice", "canonical_url": "https://rail.example/notice",
        "retrieval_timestamp": datetime.now(timezone.utc), "extraction_status": "failed",
    })
    prior = Evidence(source_id=source.source_id, content="An older excerpt", associated_subquestion_ids=["date"])
    store.save_evidence(owner, job, plan.id, [source], [prior])
    claim = journal.claim(owner, job)
    assert claim is not None

    def report_for(item):
        return ResearchReport(title="Rail", executive_summary="Rail notice", methodology="Read the notice.",
                              key_findings=[ResearchClaim(statement=item.content, evidence_ids=[item.evidence_id],
                                                          confidence=0.8)],
                              sources=[item.source_id], conclusion="See the notice.")

    with pytest.raises(InvalidResearchLinks):
        journal.finish(claim, "completed", report_for(prior))
    assert store.list_reports(owner, job) == []
    current = Evidence(source_id=source.source_id, content="Current excerpt", associated_subquestion_ids=["date"])
    journal.commit_step(claim, "evidence", lambda repo: (repo.save_evidence(plan.id, [], [current]) or {}))
    report = journal.finish(claim, "completed", report_for(current))
    assert report is not None
    with pytest.raises(IntegrityError), engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO report_citations (job_id,report_id,evidence_id) VALUES (:job,:report,:evidence)"
        ), {"job": job, "report": report.id, "evidence": prior.evidence_id})
