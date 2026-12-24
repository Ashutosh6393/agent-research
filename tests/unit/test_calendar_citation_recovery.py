import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest

from agent_research.agent.nodes.quality import ClaimReviews
from agent_research.agent.nodes.quality_steps import Calls, QualitySteps
from agent_research.agent.nodes.reporting import ReportDraft
from agent_research.agent.nodes.retrieve import Retrieval
from agent_research.agent.state import ResearchState
from agent_research.evaluation.dataset import DEFAULT_DATASET, load_dataset
from agent_research.evaluation.runner import evaluate_report
from agent_research.research.interfaces import StructuredModelProvider
from agent_research.research.schemas import Evidence, ResearchClaim, ResearchReport, ResearchRequest
from agent_research.research.schemas.evidence import SourceLink

CALENDAR = "https://aa.usno.navy.mil/faq/calendars"
EXAMPLE = "For example, the years 1700, 1800, and 1900 are not leap years, but the year 2000 is."


@pytest.mark.parametrize("scenario", ["saved", "prose", "wrong", "clipped", "unapproved", "contradicted"])
def test_calendar_facts_survive_invalid_citation_choice_without_a_second_call(scenario, tmp_path):
    text = EXAMPLE
    source_url = CALENDAR
    verdict = "supported"
    if scenario in {"saved", "prose"} and (archive := os.environ.get("AGENT_RESEARCH_SAVED_LEAP_REPORT")):
        candidate = json.loads(Path(archive).read_text(encoding="utf-8"))["candidate"]
        source_id = next(s["source_id"] for s in candidate["sources"] if s["canonical_url"] == CALENDAR)
        text = next(e["content"] for e in candidate["evidence"] if e["source_id"] == source_id
                    and "1900" in e["content"] and "2000" in e["content"])
    if scenario == "wrong":
        text = EXAMPLE.replace("are not", "are")
    if scenario == "clipped":
        text = EXAMPLE.rstrip(".")
    if scenario == "unapproved":
        source_url = "https://aa.usno.navy.mil/faq/other"
    if scenario == "contradicted":
        verdict = "contradicted"

    dataset = load_dataset(DEFAULT_DATASET.with_name("creator-topics-v4.json"))
    case = next(case for case in dataset.cases if case.id == "gregorian-leap-years")
    item = Evidence(source_id=uuid4(), content=text, associated_subquestion_ids=["years"])
    source = SourceLink(source_id=item.source_id, canonical_url=source_url)
    calls_made = []

    def reply(task, schema, *, provider):
        calls_made.append(schema)
        if scenario == "prose":
            return schema.model_validate({"reviews": [{"index": 0, "verdict": "supported", "citations": [
                {"evidence_id": str(item.evidence_id), "quote": EXAMPLE},
            ]}]})
        return schema.model_validate({"reviews": [{"index": 0, "verdict": verdict, "citation_choices": [999]}]})

    model = cast(StructuredModelProvider, object())
    calls = cast(Calls, SimpleNamespace(model=model, request=ResearchRequest(query=case.question), reply=reply))
    retrieval = cast(Retrieval, SimpleNamespace(review_sources=True, rounds=2, source_by_content={"page": source}))
    statement = ("As for 2000, the calendar included an extra day that February."
                 if scenario == "prose" else "2000 was a leap year.")
    draft = ReportDraft(findings=[ResearchClaim(statement=statement, confidence=0.9,
                                                evidence_ids=[item.evidence_id])])
    state: ResearchState = {
        "format_version": 2, "job_id": str(uuid4()), "execution_id": str(uuid4()), "request": {}, "issues": [],
        "draft": draft.model_dump(mode="json"), "evidence": [item.model_dump(mode="json")],
        "plan": {"objective": "Check both years", "sub_questions": [
            {"id": "years", "question": "Why was 1900 not a leap year while 2000 was?"}],
            "search_queries": [{"subquestion_id": "years", "query": "Gregorian calendar 1900 2000"}]},
    }
    result = QualitySteps(model, calls, retrieval).verify(state)
    assert calls_made == [ClaimReviews]
    report = ResearchReport.model_validate(result["report"])
    scores = evaluate_report(case, report, [item], [source])
    if scenario in {"saved", "prose"}:
        assert (scores["research_completeness"].passed_items, scores["research_completeness"].checked_items) == (2, 2)
        assert report.key_findings and all(f.evidence_ids == [item.evidence_id] for f in report.key_findings)
        assert report.sources == [item.source_id]
        if scenario == "prose":
            assert len(report.key_findings) == 2
            assert all(f.statement != statement for f in report.key_findings)
        (tmp_path / "calendar-recovery.json").write_text(json.dumps({
            "result": result, "citation_url": str(source.canonical_url), "ceiling_usd": "0.38", "paid_calls": 0,
            "scores": {k: v.model_dump(mode="json") for k, v in scores.items()},
        }, indent=2), encoding="utf-8")
    else:
        assert not report.key_findings
