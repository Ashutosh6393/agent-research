from decimal import Decimal

import pytest

from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.research.schemas import ModelUsage, ResearchPlan


PLAN = {
    "objective": "Check the rail notice",
    "sub_questions": [{"id": "date", "question": "When did service stop?"}],
    "search_queries": [{"subquestion_id": "date", "query": "rail notice"}],
}


def fixture_router(failure, *, backup_reply=PLAN):
    from agent_research.llm.router import ModelRoute, ModelRouter
    from agent_research.reliability.retry import RetryPolicy

    calls, events = [], []

    class Client:
        def __init__(self, name, reply):
            self.name, self.reply = name, reply

        def generate_structured(self, task, schema):
            calls.append(self.name)
            if isinstance(self.reply, FailureCode):
                raise ProviderFailure(self.reply, operation="model", provider=self.name)
            return self.reply, ModelUsage(provider=self.name, model="fixed", attempt=1)

    price = lambda _task, _tokens: Decimal("0.04")
    router = ModelRouter(primary=ModelRoute("openai", Client("openai", failure), price),
                         backup=ModelRoute("backup", Client("backup", backup_reply), price),
                         retry=RetryPolicy(clock=lambda: 0, sleep=lambda _: None, jitter=lambda _: 0),
                         on_event=events.append)
    return router, calls, events


def test_exhausted_quota_switches_once_and_validates_backup():
    from agent_research.reliability.budget import RunBudget

    router, calls, events = fixture_router(FailureCode.QUOTA)
    reply, usage = router.route("plan", ResearchPlan, deadline=5, budget=RunBudget(Decimal("0.10")))
    assert reply.objective == PLAN["objective"]
    assert usage.provider == "backup"
    assert calls == ["openai", "backup"]
    assert [event for event in events if event.kind == "fallback"][0].provider == "backup"
    assert sum(event.kind == "fallback" for event in events) == 1


@pytest.mark.parametrize("code", [FailureCode.AUTH, FailureCode.REFUSAL, FailureCode.INVALID_REQUEST])
def test_permanent_error_does_not_use_backup(code):
    from agent_research.reliability.budget import RunBudget

    router, calls, _ = fixture_router(code)
    with pytest.raises(ProviderFailure) as error:
        router.route("plan", ResearchPlan, deadline=5, budget=RunBudget(Decimal("0.50")))
    assert error.value.code == code and calls == ["openai"]


def test_invalid_backup_reply_cannot_reach_graph():
    from agent_research.reliability.budget import RunBudget

    router, calls, _ = fixture_router(FailureCode.QUOTA, backup_reply={"objective": "incomplete"})
    with pytest.raises(ProviderFailure, match="invalid_model_reply"):
        router.route("plan", ResearchPlan, deadline=5, budget=RunBudget(Decimal("0.50")))
    assert calls == ["openai", "backup"]


def test_retry_and_backup_share_the_same_budget():
    from agent_research.reliability.budget import RunBudget

    router, calls, _ = fixture_router(FailureCode.QUOTA)
    budget = RunBudget(Decimal("0.05"))
    with pytest.raises(ProviderFailure, match="model_budget_limit"):
        router.route("plan", ResearchPlan, deadline=5, budget=budget)
    assert budget.reserved == Decimal("0.04")
    assert calls == ["openai"]


def test_openai_quota_error_uses_the_provider_code_and_hides_the_raw_message():
    import httpx2
    from openai import RateLimitError
    from pydantic import SecretStr

    from agent_research.llm.openai import create_openai_provider

    request = httpx2.Request("POST", "https://example.invalid")
    response = httpx2.Response(429, request=request)

    class Client:
        def __init__(self, **options):
            pass

        def with_structured_output(self, schema, **options):
            return self

        def invoke(self, task):
            raise RateLimitError("sensitive provider reply", response=response, body={"code": "insufficient_quota"})

    provider = create_openai_provider(model_id="fixture", api_key=SecretStr(""), model_factory=Client)
    with pytest.raises(ProviderFailure, match="^quota_exhausted$") as error:
        provider.generate_structured("plan", ResearchPlan)
    assert error.value.code is FailureCode.QUOTA
