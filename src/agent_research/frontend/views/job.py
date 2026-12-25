from datetime import timedelta
from uuid import UUID

import streamlit as st

from agent_research.frontend import session
from agent_research.frontend.client import ApiError
from agent_research.frontend.report import show_report
from agent_research.frontend.text import STAGE, STATUS, cost_text, plain, when

MOVING = {"queued", "running"}
CHOICES = {"approve": "Approve", "request_edits": "Ask for changes", "reject": "Reject"}
RESULTS = {"approve": "You approved this report.", "request_edits": "Your notes were sent. A new draft is on the way.",
           "reject": "You rejected this draft. No report was saved."}
ENDINGS = {"failed": "The research failed. You can ask the question again.",
           "timed_out": "The research ran out of time before it had a report.",
           "canceled": "This research was canceled.", "rejected": "You rejected the draft, so there is no report.",
           "expired": "Nobody approved the draft in time, so there is no report."}


def notice(kind: str, message: str) -> None:
    st.session_state["notice"] = (kind, message)


def decide(job_id: str, version: int) -> None:
    """Runs before the page is drawn again, so it always uses the draft the person was looking at."""
    decision, notes = st.session_state["decision"], (st.session_state.get("notes") or "").strip()
    if decision is None:
        return notice("warning", "Choose a decision first.")
    if decision == "request_edits" and not notes:
        return notice("warning", "Say what to change.")
    try:
        session.api().review(job_id, version, decision, notes if decision == "request_edits" else None)
    except ApiError as error:
        return notice("error", session.explain(error))
    notice("success", RESULTS[decision])


def cancel(job_id: str) -> None:
    try:
        session.api().cancel(job_id)
    except ApiError as error:
        return notice("error", session.explain(error))
    notice("info", "Cancel requested. It may take a moment to stop.")


def show_cost(job: dict) -> None:
    if cost := cost_text(job.get("model_cost")):
        st.caption(plain(cost), help="Worked out from token counts and list prices. Web searches are not included.")


@st.fragment(run_every=timedelta(seconds=3))
def progress(job_id: str) -> None:
    with session.problems_shown():
        job = session.api().job(job_id)
        if job["status"] not in MOVING:
            st.rerun()
        st.progress((job["progress"] or 0) / 100, text=STAGE.get(job["current_stage"], "Researching"))
        st.caption("This page updates by itself. You can leave and come back.")
        show_cost(job)


def review_form(job_id: str, draft: dict) -> None:
    version = draft["draft_version"]
    with st.form(f"review-{version}"):
        st.radio("Your decision", list(CHOICES), index=None, format_func=CHOICES.__getitem__, key="decision",
                 horizontal=True)
        st.text_area("Notes for changes", key="notes", max_chars=2000, help="Only used when you ask for changes.")
        st.form_submit_button("Send decision", type="primary", on_click=decide, args=(job_id, version))


def show(job_id: str) -> None:
    api = session.api()
    job = api.job(job_id)
    status = job["status"]
    label, color = STATUS.get(status, (status, "gray"))
    st.title("Research")
    st.markdown(plain(job["query"] or "Question not saved"))
    st.badge(label, color=color)
    if saved := st.session_state.pop("notice", None):
        getattr(st, saved[0])(saved[1])

    if status not in MOVING:
        show_cost(job)
    if status in MOVING:
        progress(job_id)
    elif status == "awaiting_approval":
        draft = api.draft(job_id)
        st.info(f"This is draft {draft['draft_version']}. Read it, then decide below by {when(draft['expires_at'])}.")
        if draft["edits_applied"] is False:
            st.warning("Your last changes could not be made, so this is the earlier draft.")
        show_report(draft)
        review_form(job_id, draft)
    elif status in {"completed", "partial"}:
        if status == "partial":
            st.warning("Part of the question could not be answered. See the limits below.")
        show_report(api.report(job_id))
    else:
        st.info(ENDINGS.get(status, "This research has ended."))
    if status in MOVING or status == "awaiting_approval":
        st.button("Cancel this job", on_click=cancel, args=(job_id,), type="tertiary")


with session.problems_shown():
    try:
        wanted = str(UUID(st.query_params.get("job", "")))
    except ValueError:
        st.info("This research was not found. Open it from My research.")
    else:
        show(wanted)
