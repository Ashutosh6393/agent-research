"""Start the screens with `streamlit run src/agent_research/frontend/app.py`."""

import os

import streamlit as st

from agent_research.frontend import session


def main() -> None:
    st.set_page_config(page_title="Research", page_icon=":material/travel_explore:")
    if session.access_token() is None:
        st.title("Research with sources")
        st.write("Ask a question and get a report where every finding links to its source.")
        st.button("Sign in", on_click=st.login, type="primary")
        return
    with session.problems_shown():
        me = session.me()
        pages = [
            st.Page("views/ask.py", title="Ask", icon=":material/search:", default=True),
            st.Page("views/jobs.py", title="My research", icon=":material/list:"),
            st.Page("views/job.py", title="Report", visibility="hidden"),
            # The API refuses everyone else, whatever this menu shows.
            st.Page("views/admin.py", title="Admin", icon=":material/monitoring:",
                    visibility="visible" if me["admin"] else "hidden"),
        ]
        page = st.navigation(pages)
        with st.sidebar:
            st.text(session.user_name())
            st.button("Sign out", on_click=st.logout, type="tertiary")
        if os.environ.get("AGENT_RESEARCH_DEMO") == "true":
            st.warning("Sample answers. This demo returns the same report for every question.")
        page.run()


main()
