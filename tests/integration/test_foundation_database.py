import os
from pathlib import Path
from uuid import uuid4

import pytest


def test_initial_migration_creates_owned_job_tables():
    database_url = os.environ.get("AGENT_RESEARCH_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set the URL for a dedicated local PostgreSQL test database")

    from alembic import command
    from alembic.config import Config
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine, inspect, text
    from sqlalchemy.engine import make_url
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.schema import CreateSchema, DropSchema

    from agent_research.config import Settings
    from agent_research.main import create_app

    url = make_url(database_url)
    assert url.host in {"127.0.0.1", "localhost", "::1"} and url.database == "agent_research_test"
    root = Path(__file__).resolve().parents[2]
    admin = create_engine(url)
    name = "phase1_" + uuid4().hex
    with admin.begin() as connection:
        connection.execute(CreateSchema(name))
    scoped = url.update_query_dict({"options": f"-csearch_path={name}"})
    engine = create_engine(scoped)
    try:
        settings = Settings(database_url=scoped.render_as_string(hide_password=False), _env_file=None)
        with TestClient(create_app(settings=settings)) as client:
            assert client.get("/health/ready").status_code == 503
            config = Config(str(root / "alembic.ini"))
            with engine.begin() as connection:
                config.attributes["connection"] = connection
                command.upgrade(config, "head")
                assert {"users", "research_jobs"} <= set(inspect(connection).get_table_names(schema=name))
                connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": uuid4()})
            assert client.get("/health/ready").status_code == 200
            with pytest.raises(IntegrityError), engine.begin() as connection:
                connection.execute(text("INSERT INTO research_jobs (id, user_id) VALUES (:id, :owner)"),
                                   {"id": uuid4(), "owner": uuid4()})
            with engine.begin() as connection:
                config.attributes["connection"] = connection
                command.downgrade(config, "base")
                assert "research_jobs" not in inspect(connection).get_table_names(schema=name)
            assert client.get("/health/ready").status_code == 503
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(name, cascade=True))
        admin.dispose()
