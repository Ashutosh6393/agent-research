import re
from collections.abc import Callable
from decimal import Decimal
from typing import Any

from agent_research.config import Settings
from agent_research.reliability.breaker import Breaker

from .openai import ConfiguredOpenAIProvider
from .router import ModelRoute, ModelRouter

ACCOUNT_ID = re.compile(r"[0-9a-fA-F]{32}")
GATEWAY_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}")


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

    def route(provider: str, model: str, price: Decimal) -> ModelRoute:
        def estimate(_task: str, _tokens: int) -> Decimal:
            return price

        client = ConfiguredOpenAIProvider(model, token, create_model, estimate, base_url=base_url, provider=provider)
        return ModelRoute(provider, client, estimate)

    return ModelRouter(primary=route("openai", primary, primary_cost), backup=route("xai", backup, backup_cost),
                       breaker=breaker)
