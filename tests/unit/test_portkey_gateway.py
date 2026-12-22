from decimal import Decimal

import pytest
from pydantic import SecretStr

from agent_research.config import Settings
from agent_research.reliability.budget import RunBudget
from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.research.schemas import ResearchPlan


@pytest.mark.parametrize("primary_error", [FailureCode.QUOTA, FailureCode.REFUSAL])
def test_portkey_routes_openai_before_xai(primary_error):
    from agent_research.llm.portkey import create_portkey_router

    attempts = []

    class Client:
        def __init__(self, **options):
            model = options["model"]
            assert options["base_url"] == "https://aigw.portkey.ai/v1"
            assert options["api_key"] == SecretStr("fixture-gateway-key")
            assert options["max_retries"] == 0
            attempts.append(model)
            self.model = model

        def with_structured_output(self, schema, **options):
            assert schema is ResearchPlan
            return self

        def invoke(self, task):
            if self.model == "@openai-test/primary":
                raise ProviderFailure(primary_error, operation="model", provider="openai")
            return {"raw": object(), "parsed": {
                "objective": "Check the rail notice",
                "sub_questions": [{"id": "date", "question": "When did service stop?"}],
                "search_queries": [{"subquestion_id": "date", "query": "rail notice"}],
            }}

    settings = Settings(_env_file=None, portkey_api_key=SecretStr("fixture-gateway-key"),
                        portkey_openai_model="@openai-test/primary", portkey_xai_model="@xai-test/backup",
                        portkey_openai_max_call_usd=Decimal("0.05"), portkey_xai_max_call_usd=Decimal("0.05"))
    router = create_portkey_router(settings, model_factory=Client)
    budget = RunBudget(Decimal("0.10"))
    if primary_error is FailureCode.REFUSAL:
        with pytest.raises(ProviderFailure, match="provider_refusal"):
            router.route("plan", ResearchPlan, deadline=router.retry.clock() + 10, budget=budget)
        assert attempts == ["@openai-test/primary"]
    else:
        report, usage = router.route("plan", ResearchPlan, deadline=router.retry.clock() + 10, budget=budget)
        assert report.objective == "Check the rail notice"
        assert attempts == ["@openai-test/primary", "@xai-test/backup"]
        assert usage.provider == "xai" and usage.model == "@xai-test/backup"
        assert budget.reserved == Decimal("0.10")


def test_portkey_configuration_rejects_same_provider_slug():
    from agent_research.llm.portkey import create_portkey_router

    settings = Settings(_env_file=None, portkey_api_key=SecretStr("fixture-gateway-key"),
                        portkey_openai_model="@shared/primary", portkey_xai_model="@shared/backup",
                        portkey_openai_max_call_usd=Decimal("0.05"), portkey_xai_max_call_usd=Decimal("0.05"))
    with pytest.raises(ValueError, match="different Portkey provider slugs"):
        create_portkey_router(settings, model_factory=lambda **_: pytest.fail("Client created before validation"))
