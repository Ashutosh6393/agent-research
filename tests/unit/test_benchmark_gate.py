def test_release_detects_twelve_distinct_seeded_failures():
    from agent_research.evaluation.regressions import check_seeded_regressions

    results = check_seeded_regressions()
    assert len(results) == len({row.case_id for row in results}) == 12
    assert {row.defect for row in results} == {"broken_citation", "unsupported_claim", "missing_finding"}
    assert all(row.clean_passed and row.detected for row in results)
