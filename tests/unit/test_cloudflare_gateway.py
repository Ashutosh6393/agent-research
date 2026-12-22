import json
from decimal import Decimal

import httpx

from agent_research.config import Settings
from agent_research.reliability.budget import RunBudget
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
