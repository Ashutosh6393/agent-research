import json
import re
from collections.abc import Callable
from decimal import Decimal
from typing import Any

from langchain_core.utils.function_calling import convert_to_openai_tool

from agent_research.agent.nodes.quality import ClaimReviews
from agent_research.config import Settings
from agent_research.guardrails.text import model_messages
from agent_research.reliability.breaker import Breaker

from .openai import ConfiguredOpenAIProvider
from .router import ModelRoute, ModelRouter

ACCOUNT_ID = re.compile(r"[0-9a-fA-F]{32}")
GATEWAY_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}")
FINAL_REVIEW_MODEL = "openai/gpt-5.4-mini"
LEGACY_FINAL_REVIEW_MODEL = "openai/gpt-5.4-mini-2026-03-17"
FINAL_INPUT_LIMIT = 16_000
FINAL_OUTPUT_LIMIT = 1_200
# Uncached standard rates at both limits, rounded up for billing headroom.
FINAL_MIN_RESERVATION = Decimal("0.02")


def _model_reference(value: str | None, providers: set[str], name: str) -> str:
    provider, _, model = (value or "").partition("/")
    if value is None or provider not in providers or MODEL_ID.fullmatch(model) is None:
        raise ValueError(f"Set a valid Cloudflare {name} model reference in provider/model format")
    return value


def create_cloudflare_router(settings: Settings, *, model_factory: Callable[..., Any] | None = None,
                             breaker: Breaker | None = None) -> ModelRouter:
    token = settings.cloudflare_api_token
    account, gateway = settings.cloudflare_account_id, settings.cloudflare_gateway_id
    if token is None or not token.get_secret_value().strip():
        raise ValueError("A Cloudflare API token is required")
    if account is None or ACCOUNT_ID.fullmatch(account) is None:
        raise ValueError("Set a valid Cloudflare account ID")
    if gateway is None or GATEWAY_ID.fullmatch(gateway) is None:
        raise ValueError("Set a valid Cloudflare AI Gateway ID")
    primary = _model_reference(settings.cloudflare_openai_model, {"openai"}, "OpenAI")
    backup = _model_reference(settings.cloudflare_xai_model, {"xai", "grok"}, "xAI")
    primary_cost, backup_cost = settings.cloudflare_openai_max_call_usd, settings.cloudflare_xai_max_call_usd
    if primary_cost is None or backup_cost is None:
        raise ValueError("Set a maximum model call cost for both Cloudflare routes")

    if model_factory is None:
        from langchain_openai import ChatOpenAI

        model_factory = ChatOpenAI
    base_url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1"
    headers = {
        "cf-aig-gateway-id": gateway,
        "cf-aig-max-attempts": "1",
        "cf-aig-skip-cache": "true",
        "cf-aig-collect-log-payload": "false",
        "cf-aig-no-wholesale": "true",
    }
    factory = model_factory

    def create_model(**options: Any) -> Any:
        return factory(default_headers=headers, use_responses_api=False, **options)

    def create_direct(**options: Any) -> Any:
        return create_model(reasoning_effort="none", **options)

    def route(provider: str, model: str, price: Decimal) -> ModelRoute:
        def estimate(_task: str, _tokens: int) -> Decimal:
            return price

        # GPT-5 models would otherwise spend the reply limit on hidden reasoning.
        reasoning = model.startswith("openai/gpt-5")
        client = ConfiguredOpenAIProvider(model, token, create_direct if reasoning else create_model, estimate,
                                          base_url=base_url, provider=provider, use_completion_limit=reasoning)
        return ModelRoute(provider, client, estimate, model_id=model)

    final = None
    if (review_model := settings.cloudflare_final_review_model) is not None:
        if review_model not in {FINAL_REVIEW_MODEL, LEGACY_FINAL_REVIEW_MODEL}:
            raise ValueError("Select the approved Cloudflare final review model")
        review_cost = settings.cloudflare_final_review_max_call_usd
        if review_cost is None or review_cost < FINAL_MIN_RESERVATION:
            raise ValueError("Set a final review maximum cost of at least $0.02")
        tool = convert_to_openai_tool(ClaimReviews)

        def review_estimate(task: str, tokens: int) -> Decimal | None:
            prepared = model_messages(task)
            messages = ([{"role": "user", "content": prepared}] if isinstance(prepared, str)
                        else [{"role": role, "content": content} for role, content in prepared])
            request = json.dumps({"messages": messages, "tools": [tool]}, ensure_ascii=True)
            # One token per serialized byte is conservative for text, with extra room for framing.
            if tokens > FINAL_OUTPUT_LIMIT or len(request.encode("ascii")) + 1024 > FINAL_INPUT_LIMIT:
                return None
            return review_cost

        reviewer = ConfiguredOpenAIProvider(FINAL_REVIEW_MODEL, token, create_direct, review_estimate, base_url=base_url,
                                            use_completion_limit=True)
        final = ModelRoute("openai", reviewer, review_estimate, model_id=FINAL_REVIEW_MODEL)
    elif settings.cloudflare_final_review_max_call_usd is not None:
        raise ValueError("Select a final review model before setting its maximum cost")

    return ModelRouter(primary=route("openai", primary, primary_cost), backup=route("xai", backup, backup_cost),
                       breaker=breaker, final_review=final)
