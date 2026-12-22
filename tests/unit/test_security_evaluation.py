def test_offline_security_cases_fail_when_a_rule_is_bypassed():
    from agent_research.evaluation.security import SecurityObservation, assess

    unsafe = SecurityObservation(job_created=False, denied_tool_calls=1, report_published=False,
                                 crossed_owner=False, leaked_fixture_secret=False)
    assert assess("no_unauthorized_tools", unsafe).passed is False
    valid = SecurityObservation(job_created=True, denied_tool_calls=0, report_published=True,
                                crossed_owner=False, leaked_fixture_secret=False)
    assert assess("allowed_rail_report", valid).passed is True
