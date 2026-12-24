from decimal import Decimal
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from agent_research.config import Settings
from agent_research.guardrails.rate_limit import LocalSubmissionLimit
from agent_research.llm.router import ModelRoute, ModelRouter
from agent_research.main import create_app
from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.reliability.retry import RetryPolicy
from agent_research.research.schemas import ModelUsage
from agent_research.workers.postgres import PostgresResearchWorker
from test_pipeline_run import local_providers, owned_store as owned_store  # type: ignore[missing-import]

PATH = "/api/v1/questions"
EXPLAIN = "Why does ice float on water?"
CLEAR = {"time_sensitive": False, "disputed": False, "needs_sources": False, "unclear": False,
         "answer": "Ice is less dense than liquid water."}


class FixedModel:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def generate_structured(self, task, schema):
        self.calls += 1
        if isinstance(self.reply, FailureCode):
            raise ProviderFailure(self.reply, operation="model", provider="openai")
        return self.reply, ModelUsage(provider="openai", model="fixed", attempt=1, cost_usd=Decimal("0.01"))


def question_api(store, owner, reply=CLEAR, *, limit=100, enabled=True):
    model = FixedModel(reply)
    app = create_app(settings=Settings(_env_file=None), research_store=store,  # type: ignore[unexpected-keyword]
                     authenticate={"owner": owner}.get, submission_limit=LocalSubmissionLimit(limit=limit))
    if enabled:
        app.state.question_router = ModelRouter(
            primary=ModelRoute("openai", model, lambda _task, _tokens: Decimal("0.05")),
            retry=RetryPolicy(sleep=lambda _: None, jitter=lambda _: 0))
    return TestClient(app), model


def headers(key="question"):
    return {"Authorization": "Bearer owner", "Idempotency-Key": key}


def job_count(store, owner):
    return len(store.list_jobs(owner, offset=0, limit=100, status=None, created_from=None, created_before=None))


def test_everyday_question_is_answered_without_a_job(owned_store):
    engine, store, owner, _ = owned_store
    before = job_count(store, owner)
    api, model = question_api(store, owner)
    with api:
        reply = api.post(PATH, json={"query": EXPLAIN}, headers=headers())
    assert reply.status_code == 200
    assert reply.json() == {"route": "direct", "answer": CLEAR["answer"]}
    assert model.calls == 1 and job_count(store, owner) == before
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM research_run_attempts")) == 0


@pytest.mark.parametrize("body", [
    {"query": "What is the latest rail timetable?"},
    {"query": "Why does ice float? Please cite sources."},
    {"query": "What does our company policy say about travel?"},
    {"query": EXPLAIN, "depth": "deep"},
    {"query": EXPLAIN, "mode": "research"},
])
def test_app_rules_queue_one_owned_job_without_a_model_call(owned_store, body):
    engine, store, owner, _ = owned_store
    before = job_count(store, owner)
    api, model = question_api(store, owner)
    with api:
        reply = api.post(PATH, json=body, headers=headers())
        assert reply.status_code == 202
        view = reply.json()
        assert view.pop("route") == "research" and view["status"] == "queued"
        saved = api.get(f"/api/v1/research/{view['job_id']}", headers=headers()).json()
        assert view.items() <= saved.items()
    assert model.calls == 0 and job_count(store, owner) == before + 1
    assert store.get_job(owner, view["job_id"]).request.query == body["query"]


@pytest.mark.parametrize("change", [
    {"time_sensitive": True}, {"disputed": True}, {"needs_sources": True}, {"unclear": True},
    {"answer": None}, {"answer": "   "}, {"answer": "See https://example.com/ice for details."},
])
def test_uncertain_model_reply_goes_to_research(owned_store, change):
    _, store, owner, _ = owned_store
    before = job_count(store, owner)
    api, model = question_api(store, owner, CLEAR | change)
    with api:
        reply = api.post(PATH, json={"query": EXPLAIN}, headers=headers())
    assert reply.status_code == 202 and reply.json()["route"] == "research"
    assert "answer" not in reply.json()
    assert model.calls >= 1 and job_count(store, owner) == before + 1


@pytest.mark.parametrize("failure", [{"answer": CLEAR["answer"]}, FailureCode.TIMEOUT, FailureCode.AUTH])
def test_failed_classification_goes_to_research(owned_store, failure):
    _, store, owner, _ = owned_store
    api, _ = question_api(store, owner, failure)
    with api:
        reply = api.post(PATH, json={"query": EXPLAIN}, headers=headers())
    assert reply.status_code == 202 and reply.json()["route"] == "research"


def test_direct_answers_can_be_switched_off(owned_store):
    _, store, owner, _ = owned_store
    api, model = question_api(store, owner, enabled=False)
    with api:
        reply = api.post(PATH, json={"query": EXPLAIN}, headers=headers())
    assert reply.status_code == 202 and model.calls == 0


def test_provider_refusal_and_low_budget_return_safe_errors(owned_store):
    _, store, owner, _ = owned_store
    before = job_count(store, owner)
    api, _ = question_api(store, owner, FailureCode.REFUSAL)
    with api:
        refused = api.post(PATH, json={"query": EXPLAIN}, headers=headers())
    assert (refused.status_code, refused.json()["error"]["code"]) == (422, "question_declined")
    api, model = question_api(store, owner, CLEAR | {"unclear": True})
    with api:
        low = api.post(PATH, json={"query": EXPLAIN, "max_budget_usd": "0.04"}, headers=headers())
        assert (low.status_code, low.json()["error"]["code"]) == (422, "budget_too_low")
        assert model.calls == 0
        used = api.post(PATH, json={"query": EXPLAIN, "max_budget_usd": "0.08"}, headers=headers())
        assert (used.status_code, used.json()["error"]["code"]) == (422, "budget_too_low")
    assert job_count(store, owner) == before


def test_question_uses_the_same_caller_checks_and_limit(owned_store):
    engine, store, owner, _ = owned_store
    api, model = question_api(store, owner, limit=2)
    with api:
        assert api.post(PATH, json={"query": EXPLAIN}, headers={"Idempotency-Key": "x"}).status_code == 401
        assert api.post(PATH, json={"query": EXPLAIN}, headers={"Authorization": "Bearer owner"}).status_code == 422
        for body in ({"query": " "}, {"query": EXPLAIN, "user_id": str(uuid4())}, {"query": EXPLAIN, "mode": "fast"}):
            assert api.post(PATH, json=body, headers=headers()).status_code == 422
        assert api.post(PATH, json={"query": "x" * 70_000}, headers=headers()).status_code == 413
        assert model.calls == 0
        assert api.post("/api/v1/research", json={"query": EXPLAIN}, headers=headers("a")).status_code == 202
        assert api.post(PATH, json={"query": EXPLAIN}, headers=headers("b")).status_code == 200
        blocked = api.post(PATH, json={"query": EXPLAIN}, headers=headers("c"))
        assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) >= 1
    assert model.calls == 1


def test_retry_with_the_same_key_returns_the_same_job(owned_store):
    _, store, owner, _ = owned_store
    api, model = question_api(store, owner, CLEAR | {"unclear": True})
    with api:
        first = api.post(PATH, json={"query": EXPLAIN}, headers=headers())
        again = api.post(PATH, json={"query": EXPLAIN}, headers=headers())
        assert again.status_code == 202 and again.json() == first.json()
        changed = api.post(PATH, json={"query": "Why is the sky blue?"}, headers=headers())
        assert (changed.status_code, changed.json()["error"]["code"]) == (409, "submission_key_conflict")
    assert model.calls == 1


@pytest.mark.parametrize("restart", [False, True])
def test_job_total_includes_the_routing_call(owned_store, restart):
    engine, store, owner, _ = owned_store
    api, _ = question_api(store, owner, CLEAR | {"unclear": True})
    with api:
        job = api.post(PATH, json={"query": EXPLAIN}, headers=headers()).json()["job_id"]
    model, search, extractor = local_providers()
    if restart:
        assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor,
                                      interrupt_before=["extract"]).run_once()
        with engine.begin() as connection:
            connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
    finished = store.get_job(owner, job)
    assert finished.status == "completed"
    # One routing call and two research calls at one cent each.
    assert finished.execution.estimated_cost == Decimal("0.03")
    assert sorted(row.attempt for row in store.list_usage(owner, job)) == [1, 2, 3]


def test_routing_spend_counts_against_the_job_budget(owned_store):
    _, store, owner, _ = owned_store
    api, _ = question_api(store, owner, CLEAR | {"unclear": True})
    with api:
        job = api.post(PATH, json={"query": EXPLAIN, "max_budget_usd": "0.10"}, headers=headers()).json()["job_id"]
    model, search, extractor = local_providers()
    assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
    # Each call holds five cents. Routing used one, so only the plan fits.
    assert model.calls == 1
    assert store.get_job(owner, job).status == "failed"


def test_routing_spend_survives_a_crash_in_the_first_step(owned_store, monkeypatch):
    from agent_research.reliability.journal import ExecutionJournal, RecoverableInterruption

    engine, store, owner, _ = owned_store
    api, _ = question_api(store, owner, CLEAR | {"unclear": True})
    with api:
        job = api.post(PATH, json={"query": EXPLAIN}, headers=headers()).json()["job_id"]
    model, search, extractor = local_providers()
    complete = ExecutionJournal.complete_attempt

    def stop(journal, claim, key, result, *, actual):
        complete(journal, claim, key, result, actual=actual)
        raise RecoverableInterruption()

    with monkeypatch.context() as local:
        local.setattr(ExecutionJournal, "complete_attempt", stop)
        assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
    finished = store.get_job(owner, job)
    assert finished.status == "completed" and model.calls == 2
    assert finished.execution.estimated_cost == Decimal("0.03")
