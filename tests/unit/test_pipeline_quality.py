from uuid import uuid4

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
