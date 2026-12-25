import streamlit as st

from agent_research.frontend import session
from agent_research.frontend.text import STATUS, cost_text, plain, when


def first_page() -> None:
    st.session_state["page"] = 1


def move(step: int) -> None:
    st.session_state["page"] = st.session_state.get("page", 1) + step


st.title("My research")
status = st.selectbox("Status", ["all", *STATUS], format_func=lambda key: STATUS[key][0] if key in STATUS else "All",
                      key="status", on_change=first_page)
with session.problems_shown():
    page = st.session_state.get("page", 1)
    found = session.api().jobs(page=page, status=None if status == "all" else status)
    if not found["items"]:
        st.info("No research yet." if status == "all" and page == 1 else "Nothing matches.")
    for row in found["items"]:
        label, color = STATUS.get(row["status"], (row["status"], "gray"))
        with st.container(border=True):
            st.markdown(plain(row["query"] or "Question not saved"))
            badge, date, action = st.columns([2, 3, 1], vertical_alignment="center")
            badge.badge(label, color=color)
            cost = cost_text(row.get("model_cost"))
            date.caption(when(row["created_at"]) + (f" · {plain(cost)}" if cost else ""))
            if action.button("Open", key=f"open-{row['job_id']}"):
                st.switch_page("views/job.py", query_params={"job": row["job_id"]})
    newer, older = st.columns(2)
    if page > 1:
        newer.button("Newer", on_click=move, args=(-1,))
    if found["has_more"]:
        older.button("Older", on_click=move, args=(1,))
