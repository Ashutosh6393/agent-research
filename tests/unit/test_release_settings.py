import pytest

from agent_research.config import Settings


def test_production_worker_requires_tavily_credentials(monkeypatch):
    from agent_research.workers.__main__ import provider_settings

    monkeypatch.delenv("AGENT_RESEARCH_TAVILY_API_KEY", raising=False)
    settings = Settings.model_validate({
        "environment": "production",
        "database_url": "postgresql://local/test",
        "portkey_api_key": "fixed-test-placeholder",
        "portkey_openai_model": "@openai/test",
        "portkey_xai_model": "@xai/test",
        "portkey_openai_max_call_usd": "0.01",
        "portkey_xai_max_call_usd": "0.01",
    })
    with pytest.raises(ValueError, match="^AGENT_RESEARCH_TAVILY_API_KEY is required$"):
        provider_settings(settings)


def test_api_without_caller_check_cannot_start_in_production():
    from agent_research.deployment.api import create_service

    settings = Settings.model_validate({"environment": "production", "database_url": "postgresql://local/test"})
    with pytest.raises(ValueError, match="^AGENT_RESEARCH_AUTH_FACTORY is required$"):
        create_service(settings=settings)
