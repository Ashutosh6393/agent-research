from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from importlib import import_module
from typing import ContextManager, cast

from fastapi import FastAPI
from pydantic import SecretStr

from agent_research.api.routes.research import Authenticate
from agent_research.config import Settings
from agent_research.deployment.oidc import authenticate_keycloak, keycloak_admin, keycloak_keys
from agent_research.deployment.redis import create_redis_client
from agent_research.guardrails.rate_limit import RedisEval, RedisSubmissionLimit
from agent_research.llm.cloudflare import create_cloudflare_router
from agent_research.main import create_app
from agent_research.reliability.breaker import PostgresProviderBreaker


def _factory(spec: str, name: str) -> Callable[..., object]:
    module, separator, attribute = spec.partition(":")
    if separator and module and attribute:
        try:
            factory = getattr(import_module(module), attribute)
            if callable(factory):
                return factory
        except (ImportError, AttributeError):
            pass
    raise ValueError(f"{name} must name an installed module:factory")


@contextmanager
def redis_evaluator(url: SecretStr, timeout_seconds: int) -> Iterator[RedisEval]:
    with create_redis_client(url, timeout_seconds) as client:
        yield client.eval


def _enable_direct_answers(app: FastAPI, settings: Settings) -> None:
    store = app.state.research_store
    if settings.direct_answers_enabled and store is not None:
        app.state.question_router = create_cloudflare_router(settings, breaker=PostgresProviderBreaker(store.sessions))


def create_service(*, settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings(_env_file=None)  # type: ignore[unexpected-keyword]
    if settings.environment != "production":
        app = create_app(settings=settings)
        _enable_direct_answers(app, settings)
        return app

    issuer, audience = settings.oidc_issuer, settings.oidc_audience
    if not settings.auth_factory and not (issuer and audience):
        raise ValueError("AGENT_RESEARCH_AUTH_FACTORY is required")
    redis_url = settings.redis_url
    if not redis_url:
        raise ValueError("AGENT_RESEARCH_REDIS_URL is required")

    authenticate = None
    keys = None
    if settings.auth_factory:
        authenticate = cast(Authenticate, _factory(settings.auth_factory, "AGENT_RESEARCH_AUTH_FACTORY")())
        if not callable(authenticate):
            raise ValueError("AGENT_RESEARCH_AUTH_FACTORY must return a caller check")
    elif issuer and audience:
        keys = keycloak_keys(issuer, settings.database_timeout_seconds)
    redis_factory: Callable[[SecretStr, int], ContextManager[RedisEval]] = redis_evaluator
    if settings.redis_factory:
        redis_factory = cast(Callable[[SecretStr, int], ContextManager[RedisEval]],
                             _factory(settings.redis_factory, "AGENT_RESEARCH_REDIS_FACTORY"))
    app = create_app(settings=settings, authenticate=authenticate)
    _enable_direct_answers(app, settings)
    if keys is not None and issuer and audience:
        app.state.authenticate = authenticate_keycloak(issuer, audience, keys, app.state.session_factory)
        app.state.is_admin = keycloak_admin(issuer, audience, keys)
    original = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(active_app):
        async with original(active_app):
            with redis_factory(redis_url, settings.database_timeout_seconds) as evaluate:
                if not callable(evaluate):
                    raise ValueError("AGENT_RESEARCH_REDIS_FACTORY must provide a Redis evaluator")
                active_app.state.submission_limit = RedisSubmissionLimit(
                    evaluate, limit=settings.submission_limit_per_minute,
                )
                yield

    app.router.lifespan_context = lifespan
    return app
