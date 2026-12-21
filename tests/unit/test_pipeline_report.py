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
