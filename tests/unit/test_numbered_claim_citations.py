from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from pydantic import ValidationError

from agent_research.agent.nodes.quality import ClaimReview, ClaimReviews, filter_claims, resolve_review_quotes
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


def test_final_review_tool_parser_accepts_digit_strings_and_optional_null_arrays():
    evidence = Evidence(source_id=uuid4(), content="2000 was a leap year.", associated_subquestion_ids=["2000"])
    claim = ResearchClaim(statement=evidence.content, confidence=0.9, evidence_ids=[evidence.evidence_id])
    unsupported = claim.model_copy(update={"statement": "2000 was a common year."})
    parser = PydanticToolsParser(tools=[ClaimReviews], first_tool_only=True)
    review = parser.invoke(AIMessage(content="", tool_calls=[{
        "id": "fixture", "name": "ClaimReviews", "args": {"reviews": [
            {"index": "0", "verdict": "supported", "answered_subquestion_ids": None,
             "citations": [{"evidence_id": str(evidence.evidence_id), "sentence": "1"}]},
            {"index": 1, "verdict": "supported", "citations": None},
        ]},
    }]))
    reviews = resolve_review_quotes(review.reviews, {evidence.evidence_id: [evidence.content]})
    assert reviews[0].answered_subquestion_ids == []
    assert filter_claims(ReportDraft(findings=[claim, unsupported]), [evidence], reviews) == [claim]


def test_bad_review_row_cannot_block_unrelated_claims_or_hide_an_ambiguous_index():
    reviews = ClaimReviews.model_validate({"reviews": [
        {"index": 0, "verdict": "supported"},
        {"index": "0", "verdict": "invalid"},
        {"index": 1, "verdict": "uncertain"},
        {"index": 2, "verdict": "invalid"},
    ]})
    assert [review.index for review in reviews.reviews] == [1]


@pytest.mark.parametrize("number", [True, 1.0, "1.0", "sentence 1", "0", "-1"])
def test_bad_sentence_selectors_still_fail(number):
    with pytest.raises(ValidationError):
        ClaimReviews.model_validate({"reviews": [{"index": 0, "verdict": "supported", "citations": [
            {"evidence_id": str(uuid4()), "sentence": number},
        ]}]})
