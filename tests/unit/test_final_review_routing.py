from decimal import Decimal
from time import monotonic
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from agent_research.agent.nodes.quality import ClaimReviews, EvidenceReview, FollowUp
from agent_research.agent.nodes.reporting import ReportDraft
from agent_research.config import Settings
from agent_research.llm.cloudflare import create_cloudflare_router
from agent_research.reliability.budget import RunBudget
from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.research.schemas import ResearchPlan

BASE = "openai/gpt-4o-mini"
FINAL = "openai/gpt-5.4-mini-2026-03-17"
PLAN = {"objective": "Check the year", "sub_questions": [{"id": "year", "question": "Which year?"}],
        "search_queries": [{"subquestion_id": "year", "query": "official year example"}]}
SHORT_TASK = '{"instruction":"Review the sources","claims":[]}'


def configured_router(sent, *, final_price="0.05"):
    replies = {ResearchPlan: PLAN, EvidenceReview: {"assessments": []}, FollowUp: {"queries": []},
               ReportDraft: {"findings": []}, ClaimReviews: {"reviews": []}}

    class Client:
        def __init__(self, **options):
            self.options = options

        def with_structured_output(self, schema, **options):
            self.schema = schema
            return self

        def invoke(self, messages):
            sent.append((self.schema, self.options))
            return {"parsed": replies[self.schema], "raw": SimpleNamespace(usage_metadata={}), "parsing_error": None}

    final_settings = {"cloudflare_final_review_model": FINAL, "cloudflare_final_review_max_call_usd": final_price}
    settings = Settings(_env_file=None, cloudflare_api_token=SecretStr("offline-test"), cloudflare_account_id="a" * 32,
                        cloudflare_gateway_id="offline", cloudflare_openai_model=BASE, cloudflare_xai_model="xai/grok",
                        cloudflare_openai_max_call_usd=Decimal("0.05"), cloudflare_xai_max_call_usd=Decimal("0.05"),
                        **final_settings)
    return create_cloudflare_router(settings, model_factory=Client)


def test_only_final_review_uses_the_approved_model_within_the_report_cap():
    sent = []
    router = configured_router(sent)
    router.allow_recovery = False
    budget = RunBudget(Decimal("0.30"))
    stages = [ResearchPlan, EvidenceReview, FollowUp, EvidenceReview, ReportDraft, ClaimReviews]
    for schema in stages:
        router.route(SHORT_TASK, schema, deadline=monotonic() + 5, budget=budget)

    assert [s for s, _ in sent] == stages
    assert [options["model"] for _, options in sent] == [BASE] * 5 + [FINAL]
    options = sent[-1][1]
    assert options["max_completion_tokens"] == 1200 and "max_tokens" not in options
    assert options["max_retries"] == 0
    assert budget.reserved + 4 * Decimal("0.02") == Decimal("0.38")


@pytest.mark.parametrize(("price", "task"), [("0.06", SHORT_TASK), ("0.05", "a" * 16001)])
def test_final_review_stops_before_dispatch_when_reservation_or_input_exceeds_limit(price, task):
    sent = []
    router = configured_router(sent, final_price=price)
    router.allow_recovery = False
    budget = RunBudget(Decimal("0.30"))
    for _ in range(5):
        budget.reserve(Decimal("0.05"), provider="openai")
    with pytest.raises(ProviderFailure) as error:
        router.route(task, ClaimReviews, deadline=monotonic() + 5, budget=budget)
    assert error.value.code is FailureCode.BUDGET
    assert sent == [] and budget.reserved == Decimal("0.25")


def test_configured_final_reviewer_requires_a_known_price():
    with pytest.raises(ValueError, match="final review"):
        configured_router([], final_price=None)


def test_routing_keeps_final_review_money_out_of_optional_work():
    sent = []
    router = configured_router(sent)
    budget = RunBudget(Decimal("0.30"))
    for _ in range(5):
        budget.reserve(Decimal("0.05"), provider="openai")
    with pytest.raises(ProviderFailure) as error:
        router.route(SHORT_TASK, FollowUp, deadline=monotonic() + 5, budget=budget,
                     reserve_for_later=Decimal("0.05"))
    assert error.value.code is FailureCode.BUDGET
    assert sent == [] and budget.reserved == Decimal("0.25")
