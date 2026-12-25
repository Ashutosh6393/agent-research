"""A report has a summary, a section per subquestion, and a conclusion, all from checked findings."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from agent_research.agent.nodes.reporting import ReportDraft, verify_draft
from agent_research.agent.nodes.retrieve import EXCERPT_SIZE, LONG_EXCERPT_SIZE, excerpt_text
from agent_research.agent.state import RunLimits
from agent_research.research.schemas import Evidence, ResearchClaim, ResearchReport, ResearchRequest
from agent_research.research.services.run import ModelCalls

QUESTIONS = {"q1": "What does it cost?", "q2": "Does quality drop?"}


def evidence_for(*questions):
    return Evidence(source_id=uuid4(), content="It costs $5.", associated_subquestion_ids=list(questions))


def finding(evidence, statement, **parts):
    return {"statement": statement, "evidence_ids": [str(evidence.evidence_id)], "confidence": 0.9, **parts}


def test_parts_become_summary_sections_and_conclusion():
    item = evidence_for("q1", "q2")
    draft = ReportDraft.model_validate({"findings": [
        finding(item, "Yes, it saves money.", part="answer"),
        finding(item, "Quality holds.", part="detail", subquestion_id="q2"),
        finding(item, "It costs $5.", part="detail", subquestion_id="q1"),
        finding(item, "Use it between tasks.", part="conclusion"),
    ]})
    report, issues = verify_draft("Is it worth it?", QUESTIONS, [item], draft)
    assert issues == []
    assert report.executive_summary == "Yes, it saves money."
    assert report.conclusion == "Use it between tasks."
    assert [(row.subquestion_id, row.heading) for row in report.sections] == list(QUESTIONS.items())
    assert ResearchReport.model_validate(report.model_dump(mode="json")) == report


def test_a_refused_part_is_not_published_in_the_summary():
    item = evidence_for("q1", "q2")
    draft = ReportDraft.model_validate({"findings": [
        finding(item, "Read https://bad.example now.", part="answer"),
        finding(item, "It costs $5.", part="detail", subquestion_id="q1"),
    ]})
    report, issues = verify_draft("Is it worth it?", QUESTIONS, [item], draft)
    assert "model_written_link" in issues and "bad.example" not in report.model_dump_json()
    assert report.executive_summary == "It costs $5."


@pytest.mark.parametrize("parts", [{"part": "intro"}, {"part": ""}, {"subquestion_id": ""}, {"subquestion_id": 7},
                                   {"part": None, "subquestion_id": None}])
def test_a_wrong_part_does_not_lose_the_finding(parts):
    item = evidence_for("q1", "q2")
    draft = ReportDraft.model_validate({"findings": [finding(item, "It costs $5.", **parts)]})
    assert draft.findings[0].statement == "It costs $5."


def test_unknown_subquestion_gets_no_section():
    item = evidence_for("q1", "q2")
    draft = ReportDraft.model_validate({"findings": [
        finding(item, "It costs $5.", part="detail", subquestion_id="invented")]})
    report, _ = verify_draft("Is it worth it?", QUESTIONS, [item], draft)
    assert report.sections == [] and report.key_findings[0].subquestion_id is None


def test_plain_findings_keep_the_saved_form():
    item = evidence_for("q1", "q2")
    claim = ResearchClaim(statement="It costs $5.", evidence_ids=[item.evidence_id], confidence=0.9)
    report, _ = verify_draft("Is it worth it?", QUESTIONS, [item], ReportDraft(findings=[claim]))
    saved = report.model_dump(mode="json")
    assert "sections" not in saved and not {"part", "subquestion_id"} & saved["key_findings"][0].keys()


def test_long_excerpts_end_at_a_sentence_and_do_not_overlap():
    text = "This sentence has some words. " * 200
    first = excerpt_text(text, 0, 510, long=True)
    second = excerpt_text(text, 510, None, long=True)
    assert text.startswith(first) and len(first) <= 510
    assert EXCERPT_SIZE < len(second) <= LONG_EXCERPT_SIZE and second.endswith("words.")
    assert excerpt_text(text, 0, None, long=False) == text[:EXCERPT_SIZE].strip()


def writer_task(depth="standard", detailed=True, **state):
    request = ResearchRequest(query="Is it worth it?", depth=depth)
    calls = ModelCalls(SimpleNamespace(), None, uuid4(), uuid4(), request, RunLimits(), lambda: 100)
    calls.detailed = detailed
    plan = {"objective": "Check", "sub_questions": [{"id": key, "question": text} for key, text in QUESTIONS.items()],
            "search_queries": []}
    return json.loads(calls.synthesis_task({"plan": plan, "evidence": [], "execution_id": "x", "coverage": [], **state}))


def test_writer_is_asked_for_a_full_report_sized_by_depth():
    asked = {depth: writer_task(depth)["instruction"] for depth in ("quick", "standard", "deep")}
    assert all("full research report" in text and "conclusion" in text for text in asked.values())
    assert len(set(asked.values())) == 3
    assert "full research report" not in writer_task(detailed=False)["instruction"]


def test_an_edit_keeps_the_parts_but_the_owner_decides_the_length():
    text = writer_task(edit={"notes": "Shorter", "findings": ["It costs $5."]})["instruction"]
    assert "part" in text and "full research report" not in text
