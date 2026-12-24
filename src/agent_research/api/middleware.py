import json
import logging
import re
from time import perf_counter
from uuid import uuid4

from fastapi import Request

from agent_research.api.errors import error_response

request_log = logging.getLogger("agent_research.requests")
_REQUEST_ID = re.compile(r"[a-zA-Z0-9_.-]{1,64}")


class RequestFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({"event": record.getMessage(), "level": record.levelname,
                           **{name: record.__dict__[name] for name in ("request_id", "method", "status_code", "elapsed_ms")}})


def configure_request_logging() -> None:
    if not request_log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(RequestFormatter())
        request_log.addHandler(handler)
    if request_log.level == logging.NOTSET:
        request_log.setLevel(logging.INFO)


async def identify_request(request: Request, call_next):
    start = perf_counter()
    incoming = request.headers.get("X-Request-ID", "")
    request_id = incoming if _REQUEST_ID.fullmatch(incoming) else uuid4().hex
    request.state.request_id = request_id
    recorder = request.app.state.observer
    with recorder.activate(), recorder.span("api.request", root=True, method=request.method) as span:
        try:
            response = await call_next(request)
        except Exception:
            response = error_response(request, 500, "internal_error", "The request could not be completed.")
        route = getattr(request.scope.get("route"), "path", "other")
        span.set(route=route, status_code=response.status_code,
                 job_id=request.scope.get("path_params", {}).get("job_id"))
    response.headers["X-Request-ID"] = request_id
    request_log.info("request_completed", extra={
        "request_id": request_id, "method": request.method, "status_code": response.status_code,
        "elapsed_ms": round((perf_counter() - start) * 1000),
    })
    return response
