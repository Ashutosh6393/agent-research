"""Draw a report. All text in it is untrusted."""

from decimal import Decimal
from typing import Any

import streamlit as st

from agent_research.frontend.text import page_type, plain, web_link


def show_report(reply: dict[str, Any]) -> None:
    data = reply["report"]["data"]
    details = reply.get("execution_metadata") or {}
    numbers = {row["source_id"]: number for number, row in enumerate(reply["sources"], 1)}
    source_of = {row["evidence_id"]: row["source_id"] for row in reply["citations"]}
    findings = data["key_findings"]

    def cited(evidence_ids: list[str]) -> str:
        used = sorted({numbers[source_of[key]] for key in evidence_ids if source_of.get(key) in numbers})
        return f"[{', '.join(map(str, used))}]" if used else "[source not available]"

    def paragraphs(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            st.text(f"{row['statement']} {cited(row['evidence_ids'])}")
            for note in row.get("limitations", []):
                st.caption(plain(note))

    def part(name: str) -> list[dict[str, Any]]:
        return [row for row in findings if row.get("part") == name]

    st.header(plain(data["title"]))
    facts = [(details.get("search_count"), "search", "searches"), (details.get("extraction_count"), "page read", "pages read"),
             (len(reply["sources"]), "source cited", "sources cited")]
    st.caption(" · ".join(f"{count} {one if count == 1 else many}" for count, one, many in facts if count is not None))

    if answers := part("answer"):
        st.subheader("Summary")
        paragraphs(answers)
    elif not findings:
        st.text(data["executive_summary"])

    body = [row for row in findings if row.get("part") not in {"answer", "conclusion"}]
    sections = data.get("sections", [])
    for section in sections:
        st.subheader(plain(section["heading"]))
        paragraphs([row for row in body if row.get("subquestion_id") == section["subquestion_id"]])
    placed = {section["subquestion_id"] for section in sections}
    if rest := [row for row in body if row.get("subquestion_id") not in placed]:
        st.subheader("Other findings" if sections else "Findings")
        paragraphs(rest)

    if data["disagreements"]:
        st.subheader("Where sources disagree")
    for dispute in data["disagreements"]:
        with st.container(border=True):
            paragraphs(dispute["viewpoints"])
    for table in data["comparison_tables"]:
        names = [f"{number}. {name}" for number, name in enumerate(table["headings"], 1)]
        st.dataframe([dict(zip(names, row, strict=True)) for row in table["rows"]], hide_index=True)

    if conclusions := part("conclusion"):
        st.subheader("Conclusion")
        paragraphs(conclusions)
    pages = {row["source_id"]: row for row in reply.get("reading_sources", [])}
    reading = [(row, pages[row["source_id"]]) for row in data.get("reading", []) if row["source_id"] in pages]
    if reading:
        st.subheader("Further reading")
        st.caption("Pages worth opening. The summaries were written by AI and checked against each page.")
    for row, source in reading:
        link = web_link(source["canonical_url"])
        if link is None:
            continue
        with st.container(border=True):
            st.link_button(plain(source["title"]), link[0], type="tertiary", icon=":material/open_in_new:")
            st.text(f"{page_type(link[1])} · {link[1]}")
            if row["summary"]:
                st.text(row["summary"])
    if data["limitations"]:
        st.subheader("Limits")
        for note in data["limitations"]:
            st.text(f"• {note}")
    if reply["sources"]:
        st.subheader("Sources")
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
        cost = details.get("estimated_cost")
        if cost is not None:
            st.text(f"Model cost: about ${Decimal(str(cost)):.3f}")
