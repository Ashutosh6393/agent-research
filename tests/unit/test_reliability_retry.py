def test_rate_limit_retries_once_within_deadline():
    from agent_research.reliability.errors import FailureCode, ProviderFailure
    from agent_research.reliability.retry import RetryPolicy
    from agent_research.research.schemas import ResearchPlan

    plan = ResearchPlan.model_validate({
        "objective": "Check the rail notice",
        "sub_questions": [{"id": "date", "question": "When did service stop?"}],
        "search_queries": [{"subquestion_id": "date", "query": "rail notice"}],
    })
    attempts = []
    waits = []

    def operation():
        attempts.append(1)
        if len(attempts) == 1:
            raise ProviderFailure(FailureCode.RATE_LIMIT, operation="model", provider="fixture")
        return plan

    policy = RetryPolicy(clock=lambda: sum(waits), sleep=waits.append, jitter=lambda maximum: maximum / 2)
    assert policy.run(operation, deadline=2.0) == plan
    assert len(attempts) == 2
    assert waits == [0.25]
