import json
from decimal import Decimal

import httpx
import pytest

from agent_research.config import Settings
from agent_research.reliability.budget import RunBudget
from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.research.schemas import ResearchPlan


def test_cloudflare_chat_requests_fall_back_to_xai_without_gateway_retries():
    from langchain_openai import ChatOpenAI

    from agent_research.llm.cloudflare import create_cloudflare_router

    account = "a" * 32
    attempted = []
    plan = {"objective": "Check the rail notice",
            "sub_questions": [{"id": "date", "question": "When did service stop?"}],
            "search_queries": [{"subquestion_id": "date", "query": "rail notice"}]}

    def reply(request):
        assert request.method == "POST"
        assert str(request.url) == f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer local-fixture"
        assert request.headers["cf-aig-gateway-id"] == "research-test"
        assert request.headers["cf-aig-max-attempts"] == "1"
        assert request.headers["cf-aig-skip-cache"] == "true"
        assert request.headers["cf-aig-collect-log-payload"] == "false"
        assert request.headers["cf-aig-no-wholesale"] == "true"
        payload = json.loads(request.content)
        attempted.append(payload["model"])
        assert payload["tools"][0]["function"]["name"] == "ResearchPlan"
        if payload["model"] == "openai/fixture":
            return httpx.Response(429, json={"error": {"code": "insufficient_quota", "message": "fixture quota"}})
        return httpx.Response(200, json={
            "id": "local-reply", "object": "chat.completion", "created": 1, "model": "xai/fixture",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                         "tool_calls": [{"id": "local-call", "type": "function", "function": {
                             "name": "ResearchPlan", "arguments": json.dumps(plan),
                         }}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    settings = Settings.model_validate({
        "cloudflare_api_token": "local-fixture", "cloudflare_account_id": account,
        "cloudflare_gateway_id": "research-test", "cloudflare_openai_model": "openai/fixture",
        "cloudflare_xai_model": "xai/fixture", "cloudflare_openai_max_call_usd": "0.04",
        "cloudflare_xai_max_call_usd": "0.03",
    })
    with httpx.Client(transport=httpx.MockTransport(reply), trust_env=False) as client:
        router = create_cloudflare_router(settings, model_factory=lambda **options: ChatOpenAI(http_client=client, **options))
        budget = RunBudget(Decimal("0.07"))
        result, usage = router.route("Check the date", ResearchPlan, deadline=router.retry.clock() + 10, budget=budget)
    assert result.objective == "Check the rail notice"
    assert attempted == ["openai/fixture", "xai/fixture"]
    assert usage.provider == "xai" and usage.model == "xai/fixture"
    assert usage.input_tokens == 10 and budget.reserved == Decimal("0.07")


@pytest.mark.parametrize("reject_review", [False, True])
def test_final_review_uses_gateway_catalog_and_records_safe_rejection(reject_review):
    from langchain_openai import ChatOpenAI

    from agent_research.agent.nodes.quality import ClaimReviews
    from agent_research.llm.cloudflare import create_cloudflare_router

    calls = []
    catalog_id = "openai/gpt-5.4-mini"

    def reply(request):
        payload = json.loads(request.content)
        calls.append(payload)
        if payload["model"] != catalog_id:
            return httpx.Response(400, json={"error": {"code": "model_not_found", "param": "model",
                                                       "message": "private error with request details"}})
        if reject_review:
            return httpx.Response(400, json={"error": {"code": "unsupported_parameter", "param": "tool_choice",
                                                       "message": "private error with request details"}})
        return httpx.Response(200, json={
            "id": "local-review", "object": "chat.completion", "created": 1, "model": "gpt-5.4-mini-2026-03-17",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                         "tool_calls": [{"id": "local-call", "type": "function", "function": {
                             "name": "ClaimReviews", "arguments": '{"reviews": []}',
                         }}]}}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20},
        })

    settings = Settings.model_validate({
        "cloudflare_api_token": "local-fixture", "cloudflare_account_id": "a" * 32,
        "cloudflare_gateway_id": "research-test", "cloudflare_openai_model": "openai/gpt-4o-mini",
        "cloudflare_xai_model": "xai/grok", "cloudflare_openai_max_call_usd": "0.05",
        "cloudflare_xai_max_call_usd": "0.05", "cloudflare_final_review_model": "openai/gpt-5.4-mini-2026-03-17",
        "cloudflare_final_review_max_call_usd": "0.05",
    })
    events = []
    with httpx.Client(transport=httpx.MockTransport(reply), trust_env=False) as client:
        router = create_cloudflare_router(settings, model_factory=lambda **options: ChatOpenAI(http_client=client, **options))
        router.allow_recovery = False
        budget = RunBudget(Decimal("0.30"))
        params = {"deadline": router.retry.clock() + 10, "budget": budget, "observe": events.append}
        if reject_review:
            with pytest.raises(ProviderFailure, match="^invalid_provider_request$") as error:
                router.route("Check the citations", ClaimReviews, **params)
            assert error.value.code == FailureCode.INVALID_REQUEST
            assert events[-1].reason == "unsupported_parameter"
            assert "private" not in str(error.value)
        else:
            result, usage = router.route("Check the citations", ClaimReviews, **params)
            assert result.reviews == [] and usage.model == catalog_id
    payload, = calls
    assert payload["model"] == catalog_id
    assert payload["reasoning_effort"] == "none"
    assert payload["max_completion_tokens"] == 1200
    assert payload["tools"][0]["function"]["name"] == "ClaimReviews"
    assert budget.reserved == Decimal("0.05")


@pytest.mark.parametrize(("model", "direct"), [("openai/gpt-5.4-mini", True), ("openai/gpt-4o-mini", False)])
def test_main_gpt5_model_spends_its_limit_on_the_reply(model, direct):
    from agent_research.llm.cloudflare import create_cloudflare_router

    seen = {}

    def factory(**options):
        seen.update(options)
        raise ProviderFailure(FailureCode.INVALID_REPLY, operation="model", provider="openai")

    settings = Settings.model_validate({
        "cloudflare_api_token": "local-fixture", "cloudflare_account_id": "a" * 32,
        "cloudflare_gateway_id": "research-test", "cloudflare_openai_model": model,
        "cloudflare_xai_model": "xai/fixture", "cloudflare_openai_max_call_usd": "0.04",
        "cloudflare_xai_max_call_usd": "0.03",
    })
    with pytest.raises(ProviderFailure):
        create_cloudflare_router(settings, model_factory=factory).primary.client.generate_limited(
            "Check", ResearchPlan, timeout_seconds=5, output_tokens=100)
    assert (seen.get("reasoning_effort") == "none") is direct
    assert ("max_completion_tokens" in seen, "max_tokens" in seen) == (direct, not direct)
