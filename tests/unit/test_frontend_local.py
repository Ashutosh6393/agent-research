from types import SimpleNamespace

import pytest

from agent_research.config import Settings
from scripts.run_frontend_local import live_worker

KEYS = dict(tavily_api_key="fixture", cloudflare_api_token="fixture", cloudflare_account_id="a" * 32,
            cloudflare_gateway_id="local", cloudflare_openai_model="openai/gpt-5.4-mini",
            cloudflare_xai_model="xai/grok-4", cloudflare_openai_max_call_usd="0.05",
            cloudflare_xai_max_call_usd="0.05")
STORE = SimpleNamespace(sessions=None, settings=None)


def test_live_worker_uses_real_providers_and_an_evidence_reviewer():
    worker = live_worker(STORE, Settings(_env_file=None, **KEYS))
    assert worker.router is not None and worker.quality_review is worker.router.primary.client
    assert type(worker.extractor).__name__ == "PageExtractor"


@pytest.mark.parametrize("missing", ["tavily_api_key", "cloudflare_api_token"])
def test_live_worker_stops_early_without_keys(missing):
    with pytest.raises(ValueError):
        live_worker(STORE, Settings(_env_file=None, **{key: value for key, value in KEYS.items() if key != missing}))
