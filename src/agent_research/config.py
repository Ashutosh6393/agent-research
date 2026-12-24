"""Settings for the API and database migrations."""

from decimal import Decimal
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from agent_research.research.schemas.planning import MAX_BUDGET_USD, MAX_ITERATIONS, MAX_QUERY_LENGTH


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENT_RESEARCH_", env_file=".env", env_file_encoding="utf-8",
        env_ignore_empty=True, extra="ignore", hide_input_in_errors=True,
    )

    environment: Literal["development", "test", "production"] = "development"
    database_url: SecretStr | None = None
    database_timeout_seconds: int = Field(default=3, ge=2, le=10)
    database_pool_size: int = Field(default=5, ge=1, le=50)
    database_max_overflow: int = Field(default=0, ge=0, le=50)
    max_query_length: int = Field(default=MAX_QUERY_LENGTH, ge=1, le=MAX_QUERY_LENGTH)
    max_iterations: int = Field(default=MAX_ITERATIONS, ge=1, le=MAX_ITERATIONS)
    max_budget_usd: Decimal = Field(default=MAX_BUDGET_USD, gt=Decimal(0), le=MAX_BUDGET_USD)
    max_searches: int = Field(default=15, ge=1, le=15)
    max_pages: int = Field(default=30, ge=1, le=30)
    run_timeout_seconds: int = Field(default=180, ge=1, le=180)
    submission_limit_per_minute: int = Field(default=10, ge=1, le=1000)
    observability_mode: Literal["off", "offline", "otlp"] = "off"
    otlp_endpoint: str | None = None
    langfuse_base_url: str | None = None
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    cloudflare_api_token: SecretStr | None = None
    cloudflare_account_id: str | None = None
    cloudflare_gateway_id: str | None = None
    cloudflare_openai_model: str | None = None
    cloudflare_xai_model: str | None = None
    cloudflare_openai_max_call_usd: Decimal | None = Field(default=None, gt=Decimal(0), le=MAX_BUDGET_USD)
    cloudflare_xai_max_call_usd: Decimal | None = Field(default=None, gt=Decimal(0), le=MAX_BUDGET_USD)
    cloudflare_final_review_model: str | None = None
    cloudflare_final_review_max_call_usd: Decimal | None = Field(default=None, gt=Decimal(0), le=MAX_BUDGET_USD)
    direct_answers_enabled: bool = False
    research_actions_enabled: bool = False
    approval_requests_enabled: bool = True
    tavily_api_key: SecretStr | None = None
    auth_factory: str | None = None
    oidc_issuer: str | None = Field(default=None, min_length=1, max_length=512)
    oidc_audience: str | None = Field(default=None, min_length=1, max_length=255)
    redis_factory: str | None = None
    redis_url: SecretStr | None = None

    @field_validator("database_url")
    @classmethod
    def validate_postgres(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        try:
            url = make_url(value.get_secret_value())
        except (ArgumentError, ValueError):
            raise ValueError("Use a valid PostgreSQL URL") from None
        if url.drivername not in {"postgresql", "postgresql+psycopg"} or not url.database:
            raise ValueError("Use a valid PostgreSQL URL with a database name")
        return value

    @model_validator(mode="after")
    def require_production_database(self):
        if self.environment == "production" and self.database_url is None:
            raise ValueError("A PostgreSQL URL is required in production")
        return self
