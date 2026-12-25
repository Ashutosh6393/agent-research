from uuid import uuid4
from collections import Counter

import pytest
from langchain_core.messages import AIMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from pydantic import ValidationError

from agent_research.agent.nodes.quality import ClaimReview, ClaimReviews, QuotedEvidence, filter_claims, resolve_review_quotes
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


@pytest.mark.parametrize(("selection", "legacy", "reason"), [
    (["12"], False, None),
    ([1], False, "claim_review_invalid_choice"),
    ([12, 1], False, "claim_review_invalid_choice"),
    ([], False, "claim_review_no_citations"),
    ([12], True, "claim_review_invalid_choice"),
])
def test_citation_choices_are_bound_to_one_claim(selection, legacy, reason):
    source = Evidence(source_id=uuid4(), content="2000 was a leap year.", associated_subquestion_ids=["2000"])
    claim = ResearchClaim(statement=source.content, confidence=0.9, evidence_ids=[source.evidence_id])
    draft = ReportDraft(findings=[claim])
    quote = QuotedEvidence(evidence_id=source.evidence_id, quote=source.content)
    review = ClaimReview.model_validate({"index": 0, "verdict": "supported", "citation_choices": selection,
                                        "citations": [quote] if legacy else []})
    resolved = resolve_review_quotes([review], {}, choices={0: {12: quote}, 1: {1: quote}})
    rejected = Counter()
    assert filter_claims(draft, [source], resolved, rejections=rejected) == ([claim] if reason is None else [])
    assert rejected == ({} if reason is None else {reason: 1})


def test_reviewer_is_offered_only_the_numbered_choices():
    """A live model filled in both ways to cite, so every supported claim was refused."""
    import json

    from langchain_core.utils.function_calling import convert_to_openai_tool

    offered = json.dumps(convert_to_openai_tool(ClaimReviews))
    assert '"citation_choices"' in offered and '"verdict"' in offered
    assert '"citations"' not in offered and "quote" not in offered
    # Saved replies from older jobs still use the old field.
    old = {"index": 0, "verdict": "supported", "citations": [{"evidence_id": str(uuid4()), "quote": "Old reply."}]}
    assert ClaimReview.model_validate(old).model_dump(mode="json")["citations"] == old["citations"]
