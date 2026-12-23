from uuid import uuid4

import pytest

from agent_research.research.schemas import Evidence


def test_unrelated_evidence_does_not_cover_a_subquestion():
    from agent_research.agent.nodes.quality import Assessment, measure_coverage

    evidence = Evidence(source_id=uuid4(), content="Service stopped on May 3.",
                        associated_subquestion_ids=["cause"])
    assessment = Assessment(evidence_id=evidence.evidence_id, subquestion_id="cause",
                            relevance="background", credibility="firsthand", origin="Transit authority")
    result = measure_coverage(["cause"], [evidence], [assessment])
    assert result[0].status == "missing"
    assert result[0].evidence_ids == []


def test_copied_notice_does_not_count_as_independent_evidence():
    from agent_research.agent.nodes.quality import Assessment, measure_coverage

    items = [Evidence(source_id=uuid4(), content=text, associated_subquestion_ids=["date"])
             for text in ["The notice says May 3.", "The notice says May 3.", "The station log records May 3."]]
    rows = [Assessment(evidence_id=item.evidence_id, subquestion_id="date", relevance="direct",
                       credibility="secondhand", origin=origin)
            for item, origin in zip(items, ["Transit notice", "Transit notice", "Station log"])]
    assert measure_coverage(["date"], items[:2], rows[:2])[0].status == "missing"
    assert measure_coverage(["date"], items, rows)[0].status == "covered"


@pytest.mark.parametrize(("remaining", "content", "can_draft"), [
    (1, "Century years need to be divisible by 400. 1900 was not a leap year, but 2000 was.", True),
    (0, "Century years need to be divisible by 400. 1900 was not a leap year, but 2000 was.", False),
    (1, "Century years need to be divisible by 400. 1900 was not a leap year, but 2000", False),
])
def test_saved_evidence_can_reach_final_review_without_a_paid_draft(remaining, content, can_draft):
    from types import SimpleNamespace
    from typing import cast

    from agent_research.agent.nodes.quality_steps import Calls, QualitySteps
    from agent_research.agent.nodes.reporting import ReportDraft
    from agent_research.agent.nodes.retrieve import Retrieval
    from agent_research.agent.state import ResearchState
    from agent_research.research.interfaces import StructuredModelProvider
    from agent_research.research.schemas import ResearchRequest

    item = Evidence(source_id=uuid4(), content=content, associated_subquestion_ids=["years"])
    model = cast(StructuredModelProvider, object())
    calls = cast(Calls, SimpleNamespace(
        model=model, request=ResearchRequest(query="Were 1900 and 2000 leap years?"),
        can_reserve=lambda tasks: len(tasks) <= remaining, synthesis_task=lambda state: "draft",
    ))
    source = SimpleNamespace(source_id=item.source_id, canonical_url=SimpleNamespace(host="aa.usno.navy.mil"))
    retrieval = cast(Retrieval, SimpleNamespace(review_sources=True, source_by_content={"key": source}))
    state: ResearchState = {
        "format_version": 2, "job_id": str(uuid4()), "execution_id": str(uuid4()), "request": {},
        "issues": ["evidence_review_unavailable"], "evidence": [item.model_dump(mode="json")],
        "plan": {"objective": "Check both years", "sub_questions": [
            {"id": "years", "question": "Were 1900 and 2000 leap years?"}],
            "search_queries": [{"subquestion_id": "years", "query": "Gregorian leap years 1900 2000"}]},
    }
    result = QualitySteps(model, calls, retrieval).synthesize(state)
    if can_draft:
        draft = ReportDraft.model_validate(result["draft"])
        assert result["draft_from_excerpt"]
        assert draft.findings[0].statement == content
        assert draft.findings[0].evidence_ids == [item.evidence_id]
    else:
        assert "draft" not in result
        assert "synthesis_budget_limit" in result["issues"]
