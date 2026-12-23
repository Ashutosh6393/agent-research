from decimal import Decimal
from pathlib import Path

import pytest


def test_single_report_preview_counts_one_case_and_one_strategy(capsys):
    from agent_research.evaluation.dataset import DEFAULT_DATASET
    from scripts.run_benchmark_pilot import main

    dataset = Path(DEFAULT_DATASET).with_name("creator-topics-v1.json")
    main(["--dataset", str(dataset), "--case", "gregorian-leap-years", "--strategy", "targeted",
          "--model-cap", "0.30", "--search-cap", "0.02"])

    assert "1 question, 1 strategy, reserved ceiling $0.38" in capsys.readouterr().out


def test_two_dollar_preflight_counts_all_arms_and_searches():
    from agent_research.evaluation.pilot import pilot_ceiling

    assert pilot_ceiling(1, Decimal("0.30"), Decimal("0.02"), 4) == Decimal("1.08")
    with pytest.raises(ValueError, match="exceeds the approved"):
        pilot_ceiling(2, Decimal("0.30"), Decimal("0.02"), 4)


def test_live_pilot_stops_before_database_or_provider_setup_without_keys(monkeypatch, capsys):
    from agent_research.config import Settings
    from scripts import run_benchmark_pilot

    monkeypatch.setattr(run_benchmark_pilot, "Settings", lambda: Settings(_env_file=None,
                        cloudflare_api_token=None, tavily_api_key=None))

    def unexpected():
        pytest.fail("Missing credentials must stop the live pilot before setup")

    monkeypatch.setattr(run_benchmark_pilot, "local_url", unexpected)
    with pytest.raises(SystemExit):
        run_benchmark_pilot.main(["--live", "--model-cap", "0.3", "--search-cap", "0.02"])
    assert "Cloudflare API token and Tavily API key" in capsys.readouterr().err


def test_pilot_tavily_requests_are_limited_to_basic_search():
    import json

    import httpx
    from pydantic import SecretStr

    from agent_research.tools.search.tavily import create_tavily_provider

    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["search_depth"] == "basic"
        assert body["auto_parameters"] is False
        return httpx.Response(200, json={"results": []})

    search = create_tavily_provider(api_key=SecretStr(""), transport=httpx.MockTransport(reply),
                                    basic_only=True)
    assert search.search("redis ttl") == []
