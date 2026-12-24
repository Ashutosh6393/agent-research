import pytest

from agent_research.config import Settings
from agent_research.deployment.api import create_service

CLOUDFLARE = {
    "cloudflare_api_token": "fixture", "cloudflare_account_id": "a" * 32, "cloudflare_gateway_id": "local",
    "cloudflare_openai_model": "openai/fixed", "cloudflare_xai_model": "xai/fixed",
    "cloudflare_openai_max_call_usd": "0.05", "cloudflare_xai_max_call_usd": "0.05",
}


def service(**values):
    return create_service(settings=Settings(_env_file=None, database_url="postgresql://local/test", **values))


def test_direct_answers_are_off_even_when_provider_settings_exist():
    assert service(**CLOUDFLARE).state.question_router is None


def test_direct_answers_need_the_gateway_settings():
    with pytest.raises(ValueError, match="Cloudflare API token"):
        service(direct_answers_enabled=True)


def test_direct_answers_use_the_approved_provider_order():
    router = service(direct_answers_enabled=True, **CLOUDFLARE).state.question_router
    assert (router.primary.provider, router.backup.provider) == ("openai", "xai")
