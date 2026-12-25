"""Draw a report. All text in it is untrusted."""

from typing import Any

import streamlit as st

from agent_research.frontend.text import plain, web_link


def show_report(reply: dict[str, Any]) -> None:
    data = reply["report"]["data"]
    numbers = {row["source_id"]: number for number, row in enumerate(reply["sources"], 1)}
    source_of = {row["evidence_id"]: row["source_id"] for row in reply["citations"]}

    def cited(evidence_ids: list[str]) -> str:
        used = sorted({numbers[source_of[key]] for key in evidence_ids if source_of.get(key) in numbers})
        return "Source " + ", ".join(map(str, used)) if used else "Source not available"

    st.subheader(plain(data["title"]))
    if data["key_findings"]:
        st.markdown("**Findings**")
    else:
        st.text(data["executive_summary"])
    for finding in data["key_findings"]:
        with st.container(border=True):
            st.text(finding["statement"])
            st.caption(cited(finding["evidence_ids"]))
            for note in finding["limitations"]:
                st.text(note)
    if data["disagreements"]:
        st.markdown("**Where sources disagree**")
    for dispute in data["disagreements"]:
        with st.container(border=True):
            for side in dispute["viewpoints"]:
                st.text(side["statement"])
                st.caption(cited(side["evidence_ids"]))
    for table in data["comparison_tables"]:
        names = [f"{number}. {name}" for number, name in enumerate(table["headings"], 1)]
        st.dataframe([dict(zip(names, row, strict=True)) for row in table["rows"]], hide_index=True)
    if data["limitations"]:
        st.markdown("**Limits**")
        for note in data["limitations"]:
            st.text(note)
    if reply["sources"]:
        st.markdown("**Sources**")
    for row in reply["sources"]:
        link = web_link(row["canonical_url"])
        number, title = numbers[row["source_id"]], row["title"]
        if link is None:
            st.text(f"{number}. {title}")
        else:
            st.link_button(f"{number}\\. {plain(title)}", link[0], type="tertiary", icon=":material/open_in_new:")
            st.text(link[1])
    with st.expander("How this was made"):
        st.text(data["methodology"])
        details = reply.get("execution_metadata") or {}
        cost = details.get("estimated_cost")
        if cost is not None:
            st.text(f"Cost: ${cost}")
