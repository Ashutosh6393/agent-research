from uuid import uuid4

from agent_research.agent.nodes.quality import ClaimReview, filter_claims, resolve_review_quotes
from agent_research.agent.nodes.reporting import ReportDraft
from agent_research.research.schemas import Evidence, ResearchClaim


def test_numbered_citation_resolves_only_to_the_supplied_sentence():
    evidence = Evidence(source_id=uuid4(), content="The rule has exceptions. The year 1900 was not a leap year.",
                        associated_subquestion_ids=["1900"])
    claim = ResearchClaim(statement="1900 was not a leap year.", confidence=0.9,
                          evidence_ids=[evidence.evidence_id])
    draft = ReportDraft(findings=[claim])
    sentences = {evidence.evidence_id: ["The rule has exceptions.", "The year 1900 was not a leap year."]}

    def review(number):
        return ClaimReview.model_validate({"index": 0, "verdict": "supported", "citations": [
            {"evidence_id": str(evidence.evidence_id), "sentence": number},
        ]})

    assert filter_claims(draft, [evidence], resolve_review_quotes([review(2)], sentences)) == [claim]
    assert filter_claims(draft, [evidence], resolve_review_quotes([review(3)], sentences)) == []
    assert filter_claims(draft, [evidence], resolve_review_quotes([review(2)], {})) == []
