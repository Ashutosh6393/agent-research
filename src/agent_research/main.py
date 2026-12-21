from collections.abc import Callable
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException

from agent_research.api.errors import error_response
from agent_research.api.middleware import configure_request_logging, identify_request

from agent_research.api.routes.health import router as health_router
from agent_research.config import Settings
from agent_research.db.session import create_database_engine, create_session_factory, schema_is_ready


def create_app(*, settings: Settings | None = None, readiness_probe: Callable[[], bool] | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()
    engine = create_database_engine(settings) if readiness_probe is None and settings.database_url is not None else None

    @asynccontextmanager
    async def lifespan(_app):
        configure_request_logging()
        try:
            yield
        finally:
            if engine is not None:
                engine.dispose()

    app = FastAPI(title="agent-research", lifespan=lifespan)
    if readiness_probe is not None:
        app.state.readiness_probe = readiness_probe
    elif engine is not None:
        app.state.readiness_probe = partial(schema_is_ready, engine)
        app.state.session_factory = create_session_factory(engine)
    else:
        app.state.readiness_probe = lambda: False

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
    return app
