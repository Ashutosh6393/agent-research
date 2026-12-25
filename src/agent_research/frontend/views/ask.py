from uuid import uuid4

import streamlit as st

from agent_research.frontend import session

DEPTH = {"quick": "Quick", "standard": "Standard", "deep": "Deep"}
ROUNDS = {"quick": 1, "standard": 2, "deep": 3}


def send(body: dict, *, approval: bool) -> dict:
    """Reuse the key until a send succeeds, so trying again cannot start a second job."""
    wanted = (body, approval)
    pending = st.session_state.get("pending")
    if pending is None or pending[0] != wanted:
        pending = st.session_state["pending"] = (wanted, str(uuid4()))
    api = session.api()
    reply = (api.research(body | {"require_approval": True}, key=pending[1]) if approval
             else api.question(body, key=pending[1]))
    del st.session_state["pending"]
    return reply


st.title("Ask a research question")
with st.form("ask"):
    question = st.text_area("Question", key="question", max_chars=5000, height=120,
                            placeholder="When did rail service stop, and why?")
    left, right = st.columns(2)
    depth = left.segmented_control("Depth", list(DEPTH), default="standard", format_func=DEPTH.__getitem__, key="depth",
                               help="How many times it may search: once, twice, or three times.")
    budget = right.slider("Spending limit", 0.05, 0.50, 0.50, 0.05, format="$%.2f", key="budget",
                          help="The research stops before it would pass this amount.")
    approval = False
    if session.me()["features"]["approval_requests"]:
        approval = st.checkbox("Let me approve the report before it is final", key="approval")
    sent = st.form_submit_button("Start research", type="primary")

if sent and not question.strip():
    st.warning("Write a question first.")
elif sent:
    with session.problems_shown():
        with st.spinner("Sending your question"):
            depth = depth or "standard"
            reply = send({"query": question.strip(), "depth": depth, "max_iterations": ROUNDS[depth],
                          "max_budget_usd": f"{budget:.2f}"},
                         approval=approval)
        if "answer" in reply:
            st.subheader("Answer")
            st.text(reply["answer"])
            st.caption("This is a short answer without sources. Choose Deep to get a researched report.")
        else:
            st.switch_page("views/job.py", query_params={"job": reply["job_id"]})
