import pytest
from pydantic import ValidationError


def test_settings_reject_missing_database_url(monkeypatch):
    from agent_research.config import Settings

    monkeypatch.setenv("AGENT_RESEARCH_ENVIRONMENT", "production")
    monkeypatch.delenv("AGENT_RESEARCH_DATABASE_URL", raising=False)
    with pytest.raises(ValidationError, match="PostgreSQL URL is required"):
        Settings(_env_file=None)


def test_settings_keep_secrets_out_of_errors(monkeypatch):
    from agent_research.config import Settings

    monkeypatch.setenv("AGENT_RESEARCH_DATABASE_URL", "mysql://user:private-password@localhost/example")
    with pytest.raises(ValidationError, match="PostgreSQL URL") as error:
        Settings(_env_file=None)
    assert "private-password" not in str(error.value)


def test_settings_load_database_url_without_exposing_it(monkeypatch):
    from agent_research.config import Settings

    monkeypatch.setenv("AGENT_RESEARCH_DATABASE_URL", "postgresql://user:demo-secret@localhost/example")
    settings = Settings(_env_file=None)
    assert settings.database_url is not None
    assert settings.database_url.get_secret_value().endswith("/example")
    assert "demo-secret" not in repr(settings)
