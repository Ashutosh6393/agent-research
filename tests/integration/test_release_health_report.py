import os

from pydantic import SecretStr
import pytest
from sqlalchemy import text

from agent_research.config import Settings
from agent_research.reliability.journal import ExecutionJournal
from agent_research.research.schemas import ResearchRequest
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]


def test_operator_health_marks_stale_worker_and_aged_queue(owned_store, tmp_path):
    from scripts.check_release_health import health_report

    redis_url = os.getenv("AGENT_RESEARCH_TEST_REDIS_URL")
    if not redis_url:
        pytest.skip("Set AGENT_RESEARCH_TEST_REDIS_URL to a local Redis server")
    engine, store, owner, _ = owned_store
    job = ExecutionJournal(store).submit(owner, "old-job", ResearchRequest(query="Rail notice"))
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_jobs SET created_at = now() - interval '1 minute' WHERE id = :job"),
                           {"job": job})
    heartbeat = tmp_path / "heartbeat.json"
    heartbeat.write_text('{"seen_at": 1}', encoding="utf-8")
    settings = Settings(_env_file=None, database_url=SecretStr(engine.url.render_as_string(hide_password=False)),
                        redis_url=SecretStr(redis_url))
    result = health_report(settings, heartbeat, max_queue_wait_seconds=10)
    assert result["database"] == "ready" and result["redis"] == "ready"
    assert result["worker"] == "stale" and result["queue"]["queued"] == 1
    assert result["alerts"] == ["worker_stale", "queue_wait_exceeded"]
    assert result["spend"] == {"known_cost_usd": "0", "unknown_cost_attempts": 0}
    assert str(job) not in str(result)
