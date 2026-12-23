from uuid import uuid4

from agent_research.research.schemas import Evidence, ResearchClaim


def test_unknown_evidence_cannot_reach_report_findings():
    from agent_research.agent.nodes.reporting import ReportDraft, verify_draft

    source = uuid4()
    collected = Evidence(source_id=source, content="Service stopped on May 3.", associated_subquestion_ids=["q1"])
    draft = ReportDraft(findings=[
        ResearchClaim(statement="Service stopped on May 3.", evidence_ids=[collected.evidence_id], confidence=0.9),
        ResearchClaim(statement="An electrical fault caused it.", evidence_ids=[uuid4()], confidence=0.9),
    ])

    report, issues = verify_draft("Rail notice", {"q1": "When did service stop?"}, [collected], draft)
    assert [finding.statement for finding in report.key_findings] == ["Service stopped on May 3."]
    assert report.sources == [source]
    assert issues == ["invalid_citation"]
    assert report.limitations
    assert "electrical fault" not in report.model_dump_json()


def test_empty_evidence_gives_a_clear_gap():
    from agent_research.agent.nodes.reporting import ReportDraft, verify_draft

    report, issues = verify_draft("Rail notice", {"q1": "What caused it?"}, [], ReportDraft(findings=[]))
    assert report.key_findings == report.sources == []
    assert issues == ["missing_coverage"]
    assert any("What caused it?" in line for line in report.limitations)


def test_model_written_links_stay_out_of_published_findings():
    from agent_research.agent.nodes.reporting import ReportDraft, verify_draft

    evidence = Evidence(source_id=uuid4(), content="Service stopped on May 3.", associated_subquestion_ids=["q1"])
    draft = ReportDraft(findings=[
        ResearchClaim(statement="Service stopped on May 3.", evidence_ids=[evidence.evidence_id],
                      confidence=0.9, limitations=["[See more](https://invented.example/link)"]),
        ResearchClaim(statement="See <https://invented.example/link>", evidence_ids=[evidence.evidence_id],
                      confidence=0.9),
    ])
    report, issues = verify_draft("Rail notice", {"q1": "When did service stop?"}, [evidence], draft)
    assert len(report.key_findings) == 1
    assert "invented.example" not in report.model_dump_json()
    assert issues == ["model_written_link"]


def test_real_date_quote_does_not_support_claim_about_cause():
    from agent_research.agent.nodes.quality import ClaimReview, filter_claims
    from agent_research.agent.nodes.reporting import ReportDraft

    evidence = Evidence(source_id=uuid4(), content="Service stopped on May 3.", associated_subquestion_ids=["cause"])
    claim = ResearchClaim(statement="An electrical fault caused the closure.", evidence_ids=[evidence.evidence_id],
                          confidence=0.9)
    row = ClaimReview(index=0, verdict="unsupported")
    assert filter_claims(ReportDraft(findings=[claim]), [evidence], [row]) == []


def test_invalid_reviewer_reply_cannot_publish_a_claim():
    from agent_research.agent.nodes.quality import ClaimReview, QuotedEvidence, filter_claims
    from agent_research.agent.nodes.reporting import ReportDraft

    evidence = Evidence(source_id=uuid4(), content="Service stopped on May 3.", associated_subquestion_ids=["date"])
    claim = ResearchClaim(statement=evidence.content, evidence_ids=[evidence.evidence_id], confidence=0.9)
    draft = ReportDraft(findings=[claim])
    valid = ClaimReview(index=0, verdict="supported", citations=[
        QuotedEvidence(evidence_id=evidence.evidence_id, quote=evidence.content)])
    invalid = ClaimReview(index=0, verdict="supported", citations=[
        QuotedEvidence(evidence_id=evidence.evidence_id, quote="May 4")])
    assert filter_claims(draft, [evidence], [valid]) == [claim]
    for rows in ([], [valid, valid], [invalid]):
        assert filter_claims(draft, [evidence], rows) == []
def test_claim_keeps_only_verified_support_from_its_own_citations():
    from collections import Counter
    from uuid import uuid4

    from agent_research.agent.nodes.quality import ClaimReview, QuotedEvidence, filter_claims
    from agent_research.agent.nodes.reporting import ReportDraft
    from agent_research.research.schemas import Evidence, ResearchClaim

    official = Evidence(source_id=uuid4(), content="1900 was not a leap year.", associated_subquestion_ids=["1900"])
    unrelated = Evidence(source_id=uuid4(), content="February has 28 days in common years.",
                         associated_subquestion_ids=["1900"])
    claim = ResearchClaim(statement=official.content, evidence_ids=[official.evidence_id, unrelated.evidence_id],
                          confidence=0.9)
    draft = ReportDraft(findings=[claim])
    review = ClaimReview(index=0, verdict="supported", citations=[
        QuotedEvidence(evidence_id=official.evidence_id, quote=official.content),
    ])
    rejected = Counter()
    verified = filter_claims(draft, [official, unrelated], [review], rejections=rejected)
    assert [item.evidence_ids for item in verified] == [[official.evidence_id]]
    assert claim.evidence_ids == [official.evidence_id, unrelated.evidence_id]
    assert not rejected

    fabricated = review.model_copy(update={"citations": [
        QuotedEvidence(evidence_id=official.evidence_id, quote="1900 was a leap year."),
    ]})
    assert filter_claims(draft, [official, unrelated], [fabricated], rejections=rejected) == []
    assert rejected == {"claim_review_quote_mismatch": 1}
