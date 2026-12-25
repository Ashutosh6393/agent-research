import streamlit as st

from agent_research.frontend import session
from agent_research.frontend.text import STATUS

PROVIDERS = {"closed": "Working", "degraded": "Recent errors", "open": "Paused after errors", "unknown": "No data yet"}
NAMES = {"openai": "OpenAI", "xai": "xAI", "tavily": "Tavily"}

st.title("Admin")
with session.problems_shown():
    data = session.api().overview()
    queue, spend = data["queue"], data["spend"]
    st.button("Refresh", icon=":material/refresh:")
    waiting, longest, cost, unknown = st.columns(4)
    waiting.metric("Waiting to start", queue["queued"], help="Ready for a worker. Drafts waiting for approval are not counted.")
    longest.metric("Longest wait", f"{round(queue['oldest_wait_seconds'])} s")
    cost.metric("Known cost", f"${spend['known_cost_usd']}", help="All time, from token counts and list prices. Web searches are not included.")
    unknown.metric("Calls without a cost", spend["unknown_cost_attempts"])
    st.subheader("Jobs")
    if data["jobs"]:
        st.dataframe([{"Status": STATUS.get(key, (key,))[0], "Jobs": count} for key, count in sorted(data["jobs"].items())],
                     hide_index=True)
    else:
        st.info("No jobs yet.")
    st.subheader("Providers")
    st.dataframe([{"Provider": NAMES.get(key, key), "State": PROVIDERS.get(state, state)}
                  for key, state in queue["providers"].items()], hide_index=True)
    st.caption("Worker health is checked on each worker, so it is not shown here.")
