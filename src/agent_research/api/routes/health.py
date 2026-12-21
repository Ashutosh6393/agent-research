from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from agent_research.api.errors import ErrorResponse, error_response

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
def liveness() -> dict[str, str]:
    # Liveness only checks that this process can answer requests.
    return {"status": "ok"}


@router.get("/ready", response_model=None, responses={503: {"model": ErrorResponse}})
def readiness(request: Request) -> dict[str, str] | JSONResponse:
    try:
        if request.app.state.readiness_probe():
            return {"status": "ok"}
    except Exception:
        # Keep failures from exposing connection details to API callers.
        pass
    return error_response(request, 503, "database_not_ready", "The database is not ready.")
