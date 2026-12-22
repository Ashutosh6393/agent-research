import re
from collections.abc import Callable
from decimal import Decimal
from typing import Any

from agent_research.config import Settings
from agent_research.reliability.breaker import Breaker

from .openai import ConfiguredOpenAIProvider
from .router import ModelRoute, ModelRouter

PORTKEY_BASE_URL = "https://aigw.portkey.ai/v1"
MODEL_REFERENCE = re.compile(r"@(?P<slug>[A-Za-z0-9][A-Za-z0-9_-]*)/[A-Za-z0-9][A-Za-z0-9._:/-]*")


def create_portkey_router(settings: Settings, *, model_factory: Callable[..., Any] | None = None,
                          breaker: Breaker | None = None) -> ModelRouter:
    key = settings.portkey_api_key
    if key is None or not key.get_secret_value().strip():
        raise ValueError("Portkey gateway credentials are required")
    primary_model, backup_model = settings.portkey_openai_model, settings.portkey_xai_model
    if primary_model is None or backup_model is None:
        raise ValueError("Set the OpenAI and xAI Portkey model references")
    primary, backup = MODEL_REFERENCE.fullmatch(primary_model), MODEL_REFERENCE.fullmatch(backup_model)
    if primary is None or backup is None:
        raise ValueError("Use Portkey model references in @provider-slug/model format")
    if primary["slug"].casefold() == backup["slug"].casefold():
        raise ValueError("OpenAI and xAI must use different Portkey provider slugs")
    primary_cost, backup_cost = settings.portkey_openai_max_call_usd, settings.portkey_xai_max_call_usd
    if primary_cost is None or backup_cost is None:
        raise ValueError("Set a maximum model call cost for both Portkey routes")
    if model_factory is None:
        from langchain_openai import ChatOpenAI

        model_factory = ChatOpenAI

    def route(provider: str, model: str, price: Decimal) -> ModelRoute:
        def estimate(_task: str, _tokens: int) -> Decimal:
            return price

        client = ConfiguredOpenAIProvider(model, key, model_factory, estimate, base_url=PORTKEY_BASE_URL,
                                          provider=provider)
        return ModelRoute(provider, client, estimate)

    return ModelRouter(primary=route("openai", primary_model, primary_cost),
                       backup=route("xai", backup_model, backup_cost), breaker=breaker)
