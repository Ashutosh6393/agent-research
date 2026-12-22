from datetime import timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import text

from agent_research.research.schemas import ResearchRequest
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]


def test_duplicate_submission_returns_the_same_job(owned_store):
    from agent_research.reliability.journal import ExecutionJournal, SubmissionConflict

    _, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    request = ResearchRequest(query="Rail notice")
    first = journal.submit(owner, "local-rail", request)
    second = journal.submit(owner, "local-rail", request)
    assert first == second
    with pytest.raises(SubmissionConflict):
        journal.submit(owner, "local-rail", ResearchRequest(query="Different question"))


def test_restart_reuses_saved_step_and_rejects_stale_worker(owned_store):
    from agent_research.reliability.journal import ExecutionJournal, StaleClaim

    engine, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    job = journal.submit(owner, "restart", ResearchRequest(query="Rail notice"))
    old = journal.claim(owner, job)
    assert old is not None
    journal.save_step(old, "search:0", {"query": "rail notice", "results": ["rail.example/notice"]})
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    second = ExecutionJournal(store)
    new = second.claim(owner, job, lease=timedelta(seconds=30))
    assert new is not None and new.execution_id == old.execution_id
    assert old.deadline == new.deadline
    assert second.read_step(new, "search:0") == {"query": "rail notice", "results": ["rail.example/notice"]}
    with pytest.raises(StaleClaim):
        journal.save_step(old, "search:1", {"results": []})


def test_cancellation_blocks_final_save(owned_store):
    from agent_research.reliability.journal import ExecutionJournal

    _, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    job = journal.submit(owner, "cancel", ResearchRequest(query="Rail notice"))
    claim = journal.claim(owner, job)
    assert claim is not None
    journal.cancel(owner, job)
    assert journal.finish(claim, "completed", None) is None
    assert store.get_job(owner, job).status == "canceled"
    assert store.list_reports(owner, job) == []


def test_uncertain_attempt_is_not_resent_and_keeps_its_charge(owned_store):
    from agent_research.reliability.errors import ProviderFailure
    from agent_research.reliability.journal import ExecutionJournal, UncertainAttempt

    engine, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    job = journal.submit(owner, "paid", ResearchRequest(query="Rail notice", max_budget_usd="0.05"))
    old = journal.claim(owner, job)
    assert old is not None
    journal.reserve(old, "plan:1", Decimal("0.04"), provider="fixture")
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    current = journal.claim(owner, job)
    assert current is not None
    with pytest.raises(UncertainAttempt):
        journal.reserve(current, "plan:1", Decimal("0.04"), provider="fixture")
    with pytest.raises(ProviderFailure, match="model_budget_limit"):
        journal.reserve(current, "plan:2", Decimal("0.02"), provider="backup")


def test_restart_after_report_commit_keeps_one_report(owned_store):
    from agent_research.reliability.journal import ExecutionJournal
    from agent_research.research.schemas import ResearchReport

    _, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    job = journal.submit(owner, str(uuid4()), ResearchRequest(query="Rail notice"))
    claim = journal.claim(owner, job)
    assert claim is not None
    report = ResearchReport(title="Rail notice", executive_summary="No evidence yet", methodology="Local test",
                            key_findings=[], sources=[], conclusion="More research needed")
    saved = journal.finish(claim, "partial", report)
    assert saved is not None and saved.version == 1
    fresh = ExecutionJournal(store)
    assert fresh.claim(owner, job) is None
    assert fresh.finish(claim, "partial", report) == saved
    assert store.list_reports(owner, job) == [saved]


def test_offline_research_run_records_a_model_fallback(owned_store):
    from agent_research.llm.router import ModelRoute, ModelRouter
    from agent_research.reliability.errors import FailureCode, ProviderFailure
    from agent_research.research.services.run import run_research
    from test_pipeline_run import local_providers  # type: ignore[missing-import]

    _, store, owner, job = owned_store
    model, search, extractor = local_providers()
    calls = []

    class Primary:
        def generate_structured(self, task, schema):
            calls.append(schema.__name__)
            if len(calls) == 1:
                raise ProviderFailure(FailureCode.QUOTA, operation="model", provider="openai")
            return model.generate_structured(task, schema)

    price = lambda _task, _tokens: Decimal("0.01")
    router = ModelRouter(primary=ModelRoute("openai", Primary(), price),
                         backup=ModelRoute("backup", model, price))
    result = run_research(owner, job, store=store, model=model, search=search, extractor=extractor, router=router)
    assert result.outcome == "completed"
    assert [row.provider for row in sorted(store.list_usage(owner, job), key=lambda row: row.attempt)] == [
        "backup", "openai",
    ]
    execution = store.get_job(owner, job).execution
    assert execution is not None and execution.fallback_count == 1
    assert execution.estimated_cost is None


def test_fresh_worker_resumes_without_repeating_saved_search(owned_store):
    from agent_research.reliability.journal import ExecutionJournal
    from agent_research.research.schemas import ResearchReport
    from agent_research.workers.research import Delivery, ExecutionWorker, RecoverableInterruption

    engine, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    job = journal.submit(owner, "worker-restart", ResearchRequest(query="Rail notice"))
    delivery = Delivery(owner_id=owner, job_id=job)
    acknowledged = []
    deferred = []

    class Queue:
        def take(self):
            return delivery

        def acknowledge(self, delivery: Delivery):
            acknowledged.append(delivery)

        def defer(self, delivery: Delivery):
            deferred.append(delivery)

    searches = []

    def search():
        searches.append("rail notice")
        return {"statement": "Service stopped on May 3."}

    def interrupted(work):
        work.step("search", search)
        raise RecoverableInterruption()

    def resume(work):
        saved = work.step("search", search)
        return "partial", ResearchReport(title="Rail notice", executive_summary=str(saved["statement"]),
                                         methodology="Fixed local search", key_findings=[], sources=[],
                                         conclusion="More evidence needed")

    first = ExecutionWorker(Queue(), journal, interrupted)
    assert first.run_once() and deferred == [delivery] and not acknowledged
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    second = ExecutionWorker(Queue(), ExecutionJournal(store), resume)
    assert second.run_once() and second.run_once()
    assert searches == ["rail notice"]
    assert acknowledged == [delivery, delivery]
    assert len(store.list_reports(owner, job)) == 1


def test_transient_search_retry_uses_the_global_search_limit(owned_store):
    from agent_research.agent.state import RunLimits
    from agent_research.llm.router import ModelRoute, ModelRouter
    from agent_research.reliability.errors import FailureCode, ProviderFailure
    from agent_research.reliability.retry import RetryPolicy
    from agent_research.research.services.run import run_research
    from test_pipeline_run import local_providers  # type: ignore[missing-import]

    _, store, owner, job = owned_store
    model, search, extractor = local_providers()
    router = ModelRouter(primary=ModelRoute("openai", model, lambda _task, _tokens: Decimal("0.01")),
                         retry=RetryPolicy(clock=lambda: 0, sleep=lambda _: None, jitter=lambda _: 0))
    calls = []

    class FlakySearch:
        def search(self, query):
            calls.append(query)
            if len(calls) == 1:
                raise ProviderFailure(FailureCode.TEMPORARY, operation="search", provider="fixture")
            return search.search(query)

    failed = run_research(owner, job, store=store, model=model, search=FlakySearch(), extractor=extractor,
                          limits=RunLimits(searches=1), router=router)
    assert calls == ["rail notice"]
    assert failed.outcome == "failed"
    next_job = store.create_job(owner, ResearchRequest(query="Rail notice after the retry"))
    calls.clear()
    model.calls = 0
    result = run_research(owner, next_job.id, store=store, model=model, search=FlakySearch(), extractor=extractor,
                          limits=RunLimits(searches=2), router=router)
    assert calls == ["rail notice", "rail notice"]
    assert result.outcome == "completed"
    execution = store.get_job(owner, next_job.id).execution
    assert execution is not None and execution.search_count == 2 and execution.retry_count == 1


def test_provider_pause_is_shared_across_worker_instances(owned_store):
    from concurrent.futures import ThreadPoolExecutor

    from agent_research.reliability.breaker import PostgresProviderBreaker

    engine, store, _, _ = owned_store
    first = PostgresProviderBreaker(store.sessions)
    second = PostgresProviderBreaker(store.sessions)
    for _ in range(3):
        assert first.acquire("fixture", now=0)
        first.failed("fixture", now=0)
    assert not second.acquire("fixture", now=0)
    with engine.begin() as connection:
        connection.execute(text("UPDATE provider_breakers SET resume_at = now() - interval '1 second'"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        probes = list(pool.map(lambda breaker: breaker.acquire("fixture", now=0), (first, second)))
    assert sorted(probes) == [False, True]
    (first if probes[0] else second).succeeded("fixture")
    assert first.acquire("fixture", now=0)


def test_completed_business_write_replays_without_creating_a_second_plan(owned_store):
    from agent_research.agent.state import JsonRecord
    from agent_research.reliability.journal import ExecutionJournal
    from agent_research.reliability.journal import RunClaim
    from agent_research.research.repositories import RecordNotFound, ResearchRepository
    from agent_research.research.schemas import ResearchPlan

    engine, store, owner, _ = owned_store
    plan = ResearchPlan.model_validate({
        "objective": "Read the rail notice",
        "sub_questions": [{"id": "date", "question": "When did rail service stop?"}],
        "search_queries": [],
    })
    journal = ExecutionJournal(store)
    job = journal.submit(owner, "atomic-plan", ResearchRequest(query="Rail notice"))
    old = journal.claim(owner, job)
    assert isinstance(old, RunClaim)

    def write(repo: ResearchRepository) -> JsonRecord:
        return {"plan_id": str(repo.save_plan(plan).id)}

    receipt = journal.commit_step(old, "plan", write)
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    second = ExecutionJournal(store)
    claim = second.claim(owner, job)
    assert claim is not None
    assert second.commit_step(claim, "plan", write) == receipt
    with pytest.raises(RecordNotFound):
        store.read_plan(owner, job, 2)


def test_research_uses_cloudflare_settings_without_direct_model_credentials(owned_store, monkeypatch):
    from pydantic import SecretStr

    from agent_research.config import Settings
    from agent_research.reliability.errors import FailureCode, ProviderFailure
    from agent_research.research.services.run import run_research
    from test_pipeline_run import local_providers  # type: ignore[missing-import]

    _, store, owner, job = owned_store
    store.settings = Settings(_env_file=None, cloudflare_api_token=SecretStr("fixture-gateway-key"),
                              cloudflare_account_id="a" * 32, cloudflare_gateway_id="test-gateway",
                              cloudflare_openai_model="openai/primary", cloudflare_xai_model="xai/backup",
                              cloudflare_openai_max_call_usd=Decimal("0.04"),
                              cloudflare_xai_max_call_usd=Decimal("0.04"))
    model, search, extractor = local_providers()
    attempts = []

    class Client:
        def __init__(self, **options):
            assert options["base_url"] == f"https://api.cloudflare.com/client/v4/accounts/{'a' * 32}/ai/v1"
            assert options["api_key"] == SecretStr("fixture-gateway-key")
            attempts.append(options["model"])

        def with_structured_output(self, schema, **options):
            self.schema = schema
            return self

        def invoke(self, task):
            import json

            if len(attempts) == 1:
                raise ProviderFailure(FailureCode.QUOTA, operation="model", provider="openai")
            if isinstance(task, list):
                task = json.dumps({"instruction": task[0][1], **json.loads(task[1][1])})
            reply, _ = model.generate_structured(task, self.schema)
            return {"parsed": reply, "raw": None}

    monkeypatch.setattr("langchain_openai.ChatOpenAI", Client)
    result = run_research(owner, job, store=store, search=search, extractor=extractor)
    assert result.outcome == "completed"
    assert attempts == ["openai/primary", "xai/backup", "openai/primary"]
    usage = sorted(store.list_usage(owner, job), key=lambda item: item.attempt)
    assert [(item.provider, item.model) for item in usage] == [
        ("xai", "xai/backup"), ("openai", "openai/primary"),
    ]
