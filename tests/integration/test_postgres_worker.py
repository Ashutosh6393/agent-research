from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import text

from agent_research.reliability.journal import ExecutionJournal
from agent_research.research.schemas import ResearchRequest
from test_pipeline_run import local_providers, owned_store as owned_store  # type: ignore[missing-import]


def test_postgres_queue_claims_a_job_once_across_workers(owned_store):
    from agent_research.workers.postgres import PostgresQueue

    _, store, owner, _ = owned_store
    job = ExecutionJournal(store).submit(owner, "queue-once", ResearchRequest(query="Rail notice"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = list(pool.map(lambda _: PostgresQueue(store).claim_next(), range(2)))
    active = [claim for claim in claims if claim is not None]
    assert len(active) == 1 and active[0].job_id == job


def test_fresh_postgres_worker_resumes_actual_graph_without_repeating_search(owned_store):
    from agent_research.workers.postgres import PostgresResearchWorker

    engine, store, owner, _ = owned_store
    job = ExecutionJournal(store).submit(owner, "restart-graph", ResearchRequest(query="When did rail service stop?"))
    model, search, extractor = local_providers()
    first = PostgresResearchWorker(store, model=model, search=search, extractor=extractor, interrupt_before=["extract"])
    assert first.run_once()
    original = store.get_job(owner, job)
    assert original.execution is not None and original.status == "running"
    assert search.calls == 1 and extractor.calls == 0
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))

    fresh = type(store)(store.sessions)
    worker = PostgresResearchWorker(fresh, model=model, search=search, extractor=extractor)
    assert worker.run_once()
    assert not worker.run_once()
    final = fresh.get_job(owner, job)
    assert final.execution is not None and final.execution.execution_id == original.execution.execution_id
    assert final.status == "completed"
    assert (model.calls, search.calls, extractor.calls) == (2, 1, 1)
    reports = fresh.list_reports(owner, job)
    assert len(reports) == 1 and reports[0].data.key_findings[0].statement == "Service stopped on May 3."
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM report_citations")) == 1


@pytest.mark.parametrize("persist_reply", [True, False])
def test_restart_after_a_model_call_replays_only_known_replies(owned_store, monkeypatch, persist_reply):
    from agent_research.reliability.journal import RecoverableInterruption
    from agent_research.workers.postgres import PostgresResearchWorker

    engine, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    job = journal.submit(owner, "restart-paid", ResearchRequest(query="Rail notice"))
    model, search, extractor = local_providers()
    complete = ExecutionJournal.complete_attempt

    def stop(journal, claim, key, result, *, actual):
        if persist_reply:
            complete(journal, claim, key, result, actual=actual)
        raise RecoverableInterruption()

    with monkeypatch.context() as local:
        local.setattr(ExecutionJournal, "complete_attempt", stop)
        assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
    assert store.get_job(owner, job).status == "running"
    assert (model.calls, search.calls) == (1, 0)
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))

    assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
    assert store.get_job(owner, job).status == ("completed" if persist_reply else "failed")
    assert search.calls == (1 if persist_reply else 0)
    assert model.calls == (2 if persist_reply else 1)
    assert len(store.list_reports(owner, job)) == int(persist_reply)


def test_cancelled_postgres_job_does_not_resume_external_calls(owned_store):
    from agent_research.workers.postgres import PostgresResearchWorker

    engine, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    job = journal.submit(owner, "cancel-graph", ResearchRequest(query="Rail notice"))
    model, search, extractor = local_providers()
    worker = PostgresResearchWorker(store, model=model, search=search, extractor=extractor, interrupt_before=["extract"])
    assert worker.run_once()
    journal.cancel(owner, job)
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    assert not PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
    assert store.get_job(owner, job).status == "canceled"
    assert extractor.calls == 0
    assert store.list_reports(owner, job) == []


def test_completed_graph_is_published_on_restart_without_model_calls(owned_store, monkeypatch):
    from agent_research.reliability.journal import RecoverableInterruption
    from agent_research.workers.postgres import PostgresResearchWorker

    engine, store, owner, _ = owned_store
    job = ExecutionJournal(store).submit(owner, "publish-later", ResearchRequest(query="Rail notice"))
    model, search, extractor = local_providers()

    def stop(*args, **kwargs):
        raise RecoverableInterruption()

    with monkeypatch.context() as local:
        local.setattr(ExecutionJournal, "finish_with_metadata", stop)
        assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
    assert store.list_reports(owner, job) == []
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
    assert (model.calls, search.calls, extractor.calls) == (2, 1, 1)
    assert len(store.list_reports(owner, job)) == 1


def test_quality_workflow_keeps_prior_round_evidence_after_resuming(owned_store):
    from scripts.run_research_offline import fixed_rail_providers

    from agent_research.workers.postgres import PostgresResearchWorker

    engine, store, owner, _ = owned_store
    job = ExecutionJournal(store).submit(owner, "quality-restart", ResearchRequest(query="When and why did it stop?"))
    model, search, extractor, quality = fixed_rail_providers("rail-follow-up")
    first = PostgresResearchWorker(store, model=model, search=search, extractor=extractor,
                                   quality_review=quality, interrupt_before=["assess"])
    assert first.run_once()
    assert len(store.list_evidence(owner, job)) == 1
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    fresh = PostgresResearchWorker(store, model=model, search=search, extractor=extractor, quality_review=quality)
    assert fresh.run_once()
    report = store.read_report(owner, job, 1).data
    assert {claim.statement for claim in report.key_findings} == {
        "Service stopped on May 3.", "Track repairs caused the closure.",
    }
    assert len(report.sources) == 2
    final = store.get_job(owner, job)
    assert final.execution is not None and final.execution.iteration_count == final.execution.search_count == 2


def test_stale_worker_cannot_write_langgraph_progress(owned_store):
    from langgraph.checkpoint.base import empty_checkpoint

    from agent_research.agent.checkpoints import PostgresProgress
    from agent_research.reliability.journal import StaleClaim

    engine, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    job = journal.submit(owner, "stale-checkpoint", ResearchRequest(query="Rail notice"))
    claim = journal.claim(owner, job)
    assert claim is not None
    old = PostgresProgress(journal, claim)
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    fresh = journal.claim(owner, job)
    assert fresh is not None
    with pytest.raises(StaleClaim):
        old.put({"configurable": {"thread_id": str(claim.execution_id)}}, empty_checkpoint(), {}, {})
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM graph_checkpoints")) == 0


def test_job_canceled_before_it_starts_is_closed_and_the_queue_goes_on(owned_store):
    from agent_research.reliability.journal import ExecutionJournal
    from agent_research.research.schemas import ResearchRequest
    from agent_research.workers.postgres import PostgresResearchWorker

    _, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    canceled = journal.submit(owner, "canceled", ResearchRequest(query="Rail notice"))
    journal.cancel(owner, canceled)
    model, search, extractor = local_providers()
    worker = PostgresResearchWorker(store, model=model, search=search, extractor=extractor)
    assert worker.run_once() is False
    assert store.get_job(owner, canceled).status == "canceled" and model.calls == 0
    journal.submit(owner, "next", ResearchRequest(query="Rail notice"))
    assert worker.run_once() and model.calls == 2
