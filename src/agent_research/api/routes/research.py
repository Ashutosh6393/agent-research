from collections.abc import Callable, Sequence
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime

from agent_research.api.errors import error_response
from agent_research.guardrails.access import documents_allowed
from agent_research.guardrails.rate_limit import SubmissionLimit
from agent_research.observability.runtime import observer
from agent_research.reliability.journal import ExecutionJournal, PriorAttempt, ReviewConflict, SubmissionConflict
from agent_research.research.repositories import JobNotFound
from agent_research.research.schemas import ResearchReport, ResearchRequest, Source
from agent_research.research.schemas.approval import ResearchSubmission, ReviewRequest
from agent_research.research.services.store import ResearchStore
from agent_research.tools.delivery import RecipientRule
from agent_research.tools.search.normalize import clean_url

router = APIRouter()
Authenticate = Callable[[str], UUID | None]


def bearer_token(request: Request) -> str | None:
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if scheme.casefold() == "bearer" and token and len(token) <= 8192 and not any(char.isspace() for char in token):
        return token
    return None


def _caller(request: Request) -> UUID:
    token = bearer_token(request)
    authenticate: Authenticate | None = request.app.state.authenticate
    if token is not None:
        owner = authenticate(token) if authenticate is not None else None
        if isinstance(owner, UUID):
            return owner
    raise HTTPException(status_code=401, headers={"WWW-Authenticate": "Bearer"})


def _store(request: Request) -> ResearchStore:
    store = request.app.state.research_store
    if store is None:
        raise HTTPException(status_code=503)
    return store


Owner = Annotated[UUID, Depends(_caller)]
Store = Annotated[ResearchStore, Depends(_store)]
Key = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128)]
JobStatus = Literal["queued", "running", "awaiting_approval", "completed", "partial", "failed", "timed_out", "canceled",
                    "rejected", "expired"]
STAGE_PROGRESS = {"plan": 10, "act": 40, "search": 30, "extract": 50, "assess": 65, "synthesize": 80, "verify": 95}
STATUS_ERRORS = {"failed": "research_failed", "timed_out": "research_timed_out"}
REVIEW_ERRORS = {
    "not_awaiting_approval": "This job is not waiting for approval.",
    "stale_draft": "This is not the latest draft. Read the latest draft and decide again.",
    "review_already_decided": "This draft already has a different decision.",
    "approval_expired": "The time to approve this draft has passed.",
    "edit_limit": "No more edits are possible. Approve or reject this draft.",
}


def _job_view(job) -> dict:
    return {"job_id": job.id, "research_id": job.id, "status": job.status,
            "created_at": job.created_at, "updated_at": job.updated_at}


def _titled_view(job, costs: dict[UUID, dict]) -> dict:
    """Jobs saved before requests were stored have no question. Jobs without a model call have no cost."""
    cost = costs.get(job.id)
    return {**_job_view(job), "query": (job.request or {}).get("query"), **({"model_cost": cost} if cost else {})}


def limit_error(request: Request, owner: UUID) -> JSONResponse | None:
    guard: SubmissionLimit | None = request.app.state.submission_limit
    if guard is None:
        return error_response(request, 503, "limit_unavailable", "Research submission is unavailable.")
    try:
        delay = guard.check(str(owner))
    except Exception:
        return error_response(request, 503, "limit_unavailable", "Research submission is unavailable.")
    if delay is not None:
        return error_response(request, 429, "submission_limit", "Wait before submitting another research job.",
                              headers={"Retry-After": str(delay)})
    return None


def submission_error(request: Request, error: ValueError) -> JSONResponse:
    if isinstance(error, SubmissionConflict):
        return error_response(request, 409, "submission_key_conflict", "The submission key is already in use.")
    return error_response(request, 422, "invalid_request", "The request did not pass validation.")


def queue_research(request: Request, owner: UUID, store: ResearchStore, key: str, data: ResearchRequest, *,
                   prior: Sequence[PriorAttempt] = (), approval: bool = False,
                   recipient: str | None = None) -> dict | JSONResponse:
    try:
        telemetry = observer()
        with telemetry.span("research.submit") as span:
            job = ExecutionJournal(store).submit(owner, key, data, trace=telemetry.link(), prior=prior,
                                                 approval=approval, recipient=recipient)
            span.set(job_id=job, outcome="completed")
            return _job_view(store.get_job(owner, job))
    except JobNotFound:
        raise HTTPException(status_code=404) from None
    except ValueError as error:
        return submission_error(request, error)


@router.post("/research/jobs", status_code=202, include_in_schema=False)
@router.post("/api/v1/research", status_code=202)
def submit(request: Request, data: ResearchSubmission, owner: Owner, store: Store, key: Key):
    if (blocked := limit_error(request, owner)) is not None:
        return blocked
    if data.approval and not request.app.state.approval_requests_enabled:
        # A retry must still find the job it already created.
        try:
            saved = ExecutionJournal(store).find(owner, key, data.as_research(), approval=True,
                                                 recipient=data.deliver_to)
        except ValueError as error:
            return submission_error(request, error)
        if saved is None:
            return error_response(request, 422, "approval_unavailable", "This service is not taking approval requests.")
        return _job_view(store.get_job(owner, saved))
    if data.deliver_to is not None:
        allowed: RecipientRule | None = request.app.state.recipient_allowed
        if allowed is None:
            return error_response(request, 422, "delivery_unavailable", "This service cannot send reports.")
        if not allowed(owner, data.deliver_to):
            return error_response(request, 422, "recipient_not_allowed", "Reports cannot be sent to this address.")
    return queue_research(request, owner, store, key, data.as_research(), approval=data.approval,
                          recipient=data.deliver_to)


@router.get("/api/v1/research")
def list_research_jobs(owner: Owner, store: Store, request: Request,
                       page: Annotated[int, Query(ge=1, le=10_000)] = 1,
                       page_size: Annotated[int, Query(ge=1, le=100)] = 20,
                       status: JobStatus | None = None, created_from: AwareDatetime | None = None,
                       created_before: AwareDatetime | None = None):
    if created_from is not None and created_before is not None and created_from >= created_before:
        return error_response(request, 422, "invalid_date_range", "The start must be before the end.")
    jobs = store.list_jobs(owner, offset=(page - 1) * page_size, limit=page_size + 1, status=status,
                           created_from=created_from, created_before=created_before)
    costs = store.model_costs(owner, [job.id for job in jobs[:page_size]])
    return {"items": [_titled_view(job, costs) for job in jobs[:page_size]], "page": page, "page_size": page_size,
            "has_more": len(jobs) > page_size}


@router.get("/research/jobs/{job_id}", include_in_schema=False)
@router.get("/api/v1/research/{job_id}")
def status(job_id: UUID, owner: Owner, store: Store):
    try:
        job, stage, extra = store.get_job_status(owner, job_id)
    except JobNotFound:
        raise HTTPException(status_code=404) from None
    current_stage = stage if stage in STAGE_PROGRESS else job.status
    progress = STAGE_PROGRESS.get(current_stage)
    if job.status == "queued":
        current_stage, progress = "queued", 0
    elif job.status == "awaiting_approval":
        current_stage, progress = "approval", 95
    elif job.status in {"completed", "partial", "rejected", "expired"}:
        current_stage, progress = "finished", 100
    error = STATUS_ERRORS.get(job.status)
    return {**_titled_view(job, store.model_costs(owner, [job_id])), "current_stage": current_stage, "progress": progress,
            "error": {"code": error} if error else None, **extra}


def _access_error(request: Request, owner: UUID, sources: list[Source]) -> JSONResponse | None:
    if documents_allowed(request.app.state.documents, owner, sources):
        return None
    return error_response(request, 403, "source_access_denied",
                          "Access to a source used by this report could not be confirmed.")


def _report_links(store: ResearchStore, owner: UUID, job_id: UUID, data: ResearchReport, sources: list[Source]) -> dict:
    used_sources = set(data.sources)
    cited = {key for finding in data.key_findings for key in finding.evidence_ids}
    cited.update(key for dispute in data.disagreements for side in dispute.viewpoints for key in side.evidence_ids)

    def view(item: Source) -> dict:
        return item.model_dump(mode="json", include={"source_id", "title", "canonical_url", "details"})

    linked = {item.source_id: item for item in sources if clean_url(str(item.canonical_url)) is not None}
    reading = [view(linked[row.source_id]) for row in data.reading if row.source_id in linked]
    return {
        "sources": [view(item) for item in sources
                    if item.source_id in used_sources and (item.details is not None or item.source_id in linked)],
        **({"reading_sources": reading} if reading else {}),
        "citations": [{"evidence_id": item.evidence_id, "source_id": item.source_id}
                      for item in store.list_evidence(owner, job_id) if item.evidence_id in cited],
    }


@router.get("/research/jobs/{job_id}/report", include_in_schema=False)
@router.get("/api/v1/research/{job_id}/report")
def report(request: Request, job_id: UUID, owner: Owner, store: Store):
    try:
        job = store.get_job(owner, job_id)
        reports = store.list_reports(owner, job_id)
        if not reports:
            raise HTTPException(status_code=404)
        current = reports[-1]
        sources = store.list_sources(owner, job_id)
        if (denied := _access_error(request, owner, sources)) is not None:
            return denied
        return {"report": current, **_report_links(store, owner, job_id, current.data, sources),
                "execution_metadata": job.execution}
    except JobNotFound:
        raise HTTPException(status_code=404) from None


@router.get("/research/jobs/{job_id}/draft", include_in_schema=False)
@router.get("/api/v1/research/{job_id}/draft")
def draft(request: Request, job_id: UUID, owner: Owner, store: Store):
    latest = ExecutionJournal(store).latest_draft(owner, job_id)
    if latest is None:
        raise HTTPException(status_code=404)
    sources = store.list_sources(owner, job_id)
    if (denied := _access_error(request, owner, sources)) is not None:
        return denied
    return {"draft_version": latest.version, "expires_at": latest.expires_at, "edits_applied": latest.edits_applied,
            "decision": latest.decision, "report": {"data": latest.report},
            **_report_links(store, owner, job_id, latest.report, sources)}


@router.post("/research/jobs/{job_id}/review", include_in_schema=False)
@router.post("/api/v1/research/{job_id}/review")
def review(request: Request, job_id: UUID, data: ReviewRequest, owner: Owner, store: Store):
    try:
        # Rejecting shows nothing, so it needs no access.
        if data.decision != "reject" and (
                denied := _access_error(request, owner, store.list_sources(owner, job_id))) is not None:
            return denied
        ExecutionJournal(store).decide(owner, job_id, data.draft_version, data.decision, data.notes)
        return _job_view(store.get_job(owner, job_id))
    except JobNotFound:
        raise HTTPException(status_code=404) from None
    except ReviewConflict as error:
        return error_response(request, 409, str(error), REVIEW_ERRORS[str(error)])


@router.post("/research/jobs/{job_id}/cancel", status_code=202, include_in_schema=False)
@router.post("/api/v1/research/{job_id}/cancel", status_code=202)
def cancel(job_id: UUID, owner: Owner, store: Store):
    try:
        ExecutionJournal(store).cancel(owner, job_id)
        return _job_view(store.get_job(owner, job_id))
    except JobNotFound:
        raise HTTPException(status_code=404) from None
