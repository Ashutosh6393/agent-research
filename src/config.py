"""Settings shared by live provider connections."""

from functools import cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    xai_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    portkey_api_key: SecretStr | None = None
    xai_model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = "grok-4"
    tavily_max_results: int = Field(default=3, ge=1)


@cache
def get_settings() -> Settings:
    # Load environment settings only when a live connection needs them.
    return Settings()
