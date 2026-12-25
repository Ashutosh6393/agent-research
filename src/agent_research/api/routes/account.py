"""Tell the caller what they may do, and give admins a summary with counts only."""

from collections.abc import Callable

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy.exc import SQLAlchemyError

from agent_research.api.errors import error_response
from agent_research.deployment.health import job_counts, model_spend, queue_health

from .research import Owner, Store, bearer_token

router = APIRouter()
AdminCheck = Callable[[str], bool]


def _is_admin(request: Request) -> bool:
    check: AdminCheck | None = request.app.state.is_admin
    token = bearer_token(request)
    return check is not None and token is not None and check(token) is True


@router.get("/api/v1/me")
def me(request: Request, _owner: Owner):
    state = request.app.state
    return {"admin": _is_admin(request),
            "features": {"direct_answers": state.question_router is not None,
                         "approval_requests": state.approval_requests_enabled}}


@router.get("/api/v1/admin/overview")
def overview(request: Request, _owner: Owner, store: Store):
    if not _is_admin(request):
        return error_response(request, 403, "admin_required", "Only an admin can see this page.")
    engine = store.sessions.kw["bind"]
    try:
        return {"jobs": job_counts(engine), "queue": queue_health(engine), "spend": model_spend(engine)}
    except SQLAlchemyError:
        raise HTTPException(status_code=503) from None
