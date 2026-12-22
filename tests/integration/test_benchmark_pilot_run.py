import json
import os
from decimal import Decimal

import pytest
from pydantic import SecretStr

from agent_research.config import Settings
from agent_research.evaluation.dataset import EvaluationDataset
from agent_research.llm.router import ModelRoute, ModelRouter
from scripts import run_benchmark_pilot
from scripts.run_research_offline import fixed_rail_providers


def test_pilot_saves_all_three_runs_with_metrics_and_usage(tmp_path, monkeypatch):
    if not os.environ.get("AGENT_RESEARCH_TEST_DATABASE_URL"):
        pytest.skip("Set the URL for a dedicated local PostgreSQL test database")
    model, search, extractor, _ = fixed_rail_providers("rail-follow-up")
    settings = Settings(_env_file=None, cloudflare_api_token=SecretStr("fixture"), tavily_api_key=SecretStr("fixture"),
                        cloudflare_openai_max_call_usd=Decimal("0.01"), cloudflare_xai_max_call_usd=Decimal("0.01"))
    monkeypatch.setattr(run_benchmark_pilot, "Settings", lambda: settings)
    monkeypatch.setattr(run_benchmark_pilot, "create_cloudflare_router",
                        lambda _: ModelRouter(primary=ModelRoute("fixture", model, lambda *_: Decimal("0.01"))))
    monkeypatch.setattr(run_benchmark_pilot, "create_tavily_provider", lambda **_: search)
    monkeypatch.setattr(run_benchmark_pilot, "PageExtractor", lambda: extractor)
    dataset = EvaluationDataset.model_validate({
        "version": "offline-test",
        "cases": [{
            "id": "case", "family": "technical", "question": "When did the rail service stop?",
            "sources": [{"id": "source", "title": "Source", "url": "https://fixture.example.org/notice",
                         "origin": "Fixture", "passage": "Service stopped on May 3."}],
            "findings": [{"id": "finding", "topic": "date", "statement": "Service stopped on May 3.",
                          "references": ["source"]}],
        }],
    })
    monkeypatch.setattr(run_benchmark_pilot, "load_dataset", lambda _: dataset)
    output = tmp_path / "results.jsonl"
    run_benchmark_pilot.main(["--live", "--model-cap", "0.30", "--search-cap", "0.02", "--output", str(output)])
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["strategy"] for row in rows] == ["broad", "parallel", "targeted"]
    assert all(row["usage"] and row["scores"] and row["candidate"] for row in rows)
    assert [row["execution"]["search_count"] for row in rows[:2]] == [1, 1]
    assert rows[2]["execution"]["search_count"] == 2
