from uuid import uuid4

from agent_research.agent.nodes.quality import Assessment, measure_coverage
from agent_research.research.schemas import Evidence


def test_general_rule_does_not_cover_an_example_even_if_reviewer_calls_it_direct():
    evidence = [
        Evidence(source_id=uuid4(), content="Century years must be divisible by 400.", associated_subquestion_ids=["1900"]),
        Evidence(source_id=uuid4(), content="1900 was not a leap year.", associated_subquestion_ids=["1900"]),
    ]
    reviews = [
        Assessment(evidence_id=row.evidence_id, subquestion_id="1900", relevance="direct",
                   credibility="firsthand", origin="Official calendar reference") for row in evidence
    ]

    generic_only = measure_coverage(["1900"], evidence[:1], reviews[:1], question_years={"1900": {"1900"}})
    specific = measure_coverage(["1900"], evidence, reviews, question_years={"1900": {"1900"}})

    assert generic_only[0].status == "missing"
    assert specific[0].status == "covered"
    assert specific[0].evidence_ids == [evidence[1].evidence_id]
