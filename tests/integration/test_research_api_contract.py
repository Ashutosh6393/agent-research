from datetime import datetime, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import text

from agent_research.main import create_app
from agent_research.reliability.journal import ExecutionJournal
from agent_research.research.schemas import ResearchRequest
from test_pipeline_run import local_providers, owned_store as owned_store  # type: ignore[missing-import]


def test_list_research_returns_only_owned_jobs_matching_filters(owned_store):
    engine, store, owner, first = owned_store
    request = ResearchRequest(query="Rail notice")
    stranger = uuid4()
    with engine.begin() as connection:
        connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": stranger})
    recent = store.create_job(owner, request).id
    outside = store.create_job(owner, request).id
    canceled = store.create_job(owner, request).id
    foreign = store.create_job(stranger, request).id
    with engine.begin() as connection:
        for job, day in ((first, 1), (recent, 2), (outside, 3), (canceled, 2), (foreign, 2)):
            connection.execute(text("UPDATE research_jobs SET created_at = :date WHERE id = :job"),
                               {"date": datetime(2026, 1, day, tzinfo=timezone.utc), "job": job})
        connection.execute(text("UPDATE research_jobs SET status = 'canceled' WHERE id = :job"), {"job": canceled})
    app = create_app(research_store=store, authenticate={"owner": owner}.get)
    with TestClient(app) as api:
        path = "/api/v1/research"
        assert api.get(path).status_code == 401
        params = {"status": "queued", "created_from": "2026-01-01T00:00:00Z",
                  "created_before": "2026-01-03T00:00:00Z", "page_size": 1}
        owner_header = {"Authorization": "Bearer owner"}
        result = api.get(path, params=params, headers=owner_header)
        assert result.status_code == 200
        assert [item["job_id"] for item in result.json()["items"]] == [str(recent)]
        assert result.json()["has_more"] is True
        result = api.get(path, params=params | {"page": 2}, headers=owner_header)
        assert [item["job_id"] for item in result.json()["items"]] == [str(first)]
        assert result.json()["has_more"] is False
        assert api.get(path, params={"page_size": 101}, headers=owner_header).status_code == 422


def test_failed_job_status_contains_safe_error_and_stage(owned_store):
    from agent_research.workers.postgres import PostgresResearchWorker

    _, store, owner, legacy = owned_store
    journal = ExecutionJournal(store)
    job = journal.submit(owner, "status-progress", ResearchRequest(query="Rail notice"))
    model, search, extractor = local_providers()
    worker = PostgresResearchWorker(store, model=model, search=search, extractor=extractor,
                                    interrupt_before=["extract"])
    app = create_app(research_store=store, authenticate={"owner": owner}.get)
    with TestClient(app) as api:
        headers = {"Authorization": "Bearer owner"}
        legacy_view = api.get(f"/api/v1/research/{legacy}", headers=headers).json()
        assert legacy_view["progress"] == 0 and legacy_view["current_stage"] == "queued"
        path = f"/api/v1/research/{job}"
        assert worker.run_once()
        running = api.get(path, headers=headers).json()
        assert running["status"] == "running"
        assert running["current_stage"] == "search" and running["progress"] == 30
        claim = worker.queue.journal
        with store.sessions.begin() as session:
            session.execute(text("UPDATE research_runs SET lease_until = now() WHERE job_id = :job"), {"job": job})
        active = claim.claim(owner, job)
        assert active is not None
        claim.finish(active, "failed", None)
        failed = api.get(path, headers=headers).json()
        assert failed["status"] == "failed" and failed["current_stage"] == "search"
        assert failed["progress"] == 30 and failed["error"] == {"code": "research_failed"}
