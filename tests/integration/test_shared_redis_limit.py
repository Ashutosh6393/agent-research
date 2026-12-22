import os
import sys
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import text

from agent_research.config import Settings
from agent_research.deployment.api import create_service
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]


def test_two_api_instances_share_redis_submission_limit(owned_store, monkeypatch):
    redis_url = os.environ.get("AGENT_RESEARCH_TEST_REDIS_URL")
    if not redis_url:
        pytest.skip("Set AGENT_RESEARCH_TEST_REDIS_URL to a dedicated local Redis server")
    parsed = urlsplit(redis_url)
    assert parsed.scheme == "redis" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}

    engine, _, owner, _ = owned_store
    other = uuid4()
    with engine.begin() as connection:
        connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": other})

    callers = {"first-user": owner, "other-user": other}
    monkeypatch.setattr(sys.modules[__name__], "fixed_caller_factory", lambda: callers.get, raising=False)
    settings = Settings(
        _env_file=None,
        environment="production",
        database_url=SecretStr(engine.url.render_as_string(hide_password=False)),
        redis_url=SecretStr(redis_url),
        redis_factory=None,
        auth_factory=f"{__name__}:fixed_caller_factory",
        submission_limit_per_minute=2,
    )

    def submit(client, key, caller="first-user"):
        return client.post(
            "/api/v1/research",
            headers={"Authorization": f"Bearer {caller}", "Idempotency-Key": key},
            json={"query": "When did rail service stop?"},
        )

    with TestClient(create_service(settings=settings)) as api_a, TestClient(create_service(settings=settings)) as api_b:
        assert submit(api_a, "a").status_code == 202
        assert submit(api_b, "b").status_code == 202
        blocked = submit(api_b, "c")
        assert blocked.status_code == 429
        assert 1 <= int(blocked.headers["Retry-After"]) <= 60
        assert submit(api_b, "other", "other-user").status_code == 202
