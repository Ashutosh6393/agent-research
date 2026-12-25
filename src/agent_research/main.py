from collections.abc import Callable
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException

from agent_research.api.errors import error_response
from agent_research.api.middleware import configure_request_logging, identify_request

from agent_research.api.routes.account import router as account_router
from agent_research.api.routes.health import router as health_router
from agent_research.api.routes.questions import router as questions_router
from agent_research.api.routes.research import Authenticate, router as research_router
from agent_research.api.security import ResearchBodyLimit
from agent_research.config import Settings
from agent_research.db.session import create_database_engine, create_session_factory, schema_is_ready
from agent_research.guardrails.rate_limit import RedisEval, RedisSubmissionLimit, SubmissionLimit
from agent_research.observability.export import configured_observer
from agent_research.observability.runtime import Observer
from agent_research.observability.metrics import register_research_metrics
from agent_research.research.interfaces import DocumentReader
from agent_research.research.services.store import ResearchStore


def create_app(*, settings: Settings | None = None, readiness_probe: Callable[[], bool] | None = None,
               research_store: ResearchStore | None = None, authenticate: Authenticate | None = None,
               submission_limit: SubmissionLimit | None = None, redis_eval: RedisEval | None = None,
               observer: Observer | None = None, documents: DocumentReader | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()
    recorder = observer if observer is not None else configured_observer(settings, service_name="agent-research-api")
    engine = create_database_engine(settings) if readiness_probe is None and settings.database_url is not None else None

    @asynccontextmanager
    async def lifespan(_app):
        configure_request_logging()
        try:
            yield
        finally:
            try:
                if observer is None:
                    recorder.close()
            finally:
                if engine is not None:
                    engine.dispose()

    app = FastAPI(title="agent-research", lifespan=lifespan)
    app.state.observer = recorder
    app.state.authenticate = authenticate
    if submission_limit is None and redis_eval is not None:
        submission_limit = RedisSubmissionLimit(redis_eval, limit=settings.submission_limit_per_minute)
    app.state.submission_limit = submission_limit
    # Nobody is an admin until a deployment supplies a check for it.
    app.state.is_admin = None
    app.state.research_store = research_store
    # Direct answers stay off until a deployment supplies a model router.
    app.state.question_router = None
    # Turning this off stops new approval jobs. Waiting drafts can still be decided.
    app.state.approval_requests_enabled = settings.approval_requests_enabled
    # Sending stays off until a deployment supplies a rule for who may receive reports.
    app.state.recipient_allowed = None
    # Reports that used an internal document stay hidden unless this reader confirms access.
    app.state.documents = documents
    if readiness_probe is not None:
        app.state.readiness_probe = readiness_probe
    elif engine is not None:
        app.state.readiness_probe = partial(schema_is_ready, engine)
        app.state.session_factory = create_session_factory(engine)
        if research_store is None:
            app.state.research_store = ResearchStore(app.state.session_factory, settings=settings)
    else:
        app.state.readiness_probe = lambda: False
    if app.state.research_store is not None:
        register_research_metrics(app.state.observer, app.state.research_store.sessions)

    app.add_middleware(ResearchBodyLimit)
    app.middleware("http")(identify_request)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException):
        if error.status_code == 404:
            return error_response(request, 404, "not_found", "The requested route was not found.")
        return error_response(request, error.status_code, "http_error", "The request could not be completed.",
                              headers=error.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, _error: RequestValidationError):
        return error_response(request, 422, "invalid_request", "The request did not pass validation.")

    app.include_router(health_router)
    app.include_router(research_router)
    app.include_router(account_router)
    app.include_router(questions_router)
    return app
