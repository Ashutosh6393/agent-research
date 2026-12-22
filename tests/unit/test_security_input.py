import asyncio


def test_oversized_research_body_is_rejected_before_parsing():
    from agent_research.api.security import ResearchBodyLimit

    submitted = []
    sent = []
    chunks = iter([
        {"type": "http.request", "body": b"x" * (32 * 1024), "more_body": True},
        {"type": "http.request", "body": b"x" * (32 * 1024), "more_body": True},
        {"type": "http.request", "body": b"x", "more_body": False},
    ])

    async def downstream(scope, receive, send):
        submitted.append(await receive())

    async def receive():
        return next(chunks)

    async def send(message):
        sent.append(message)

    app = ResearchBodyLimit(downstream)
    asyncio.run(app({"type": "http", "method": "POST", "path": "/research/jobs", "headers": []}, receive, send))
    assert submitted == []
    assert sent[0]["status"] == 413
    assert b"request_too_large" in sent[1]["body"]


def test_submission_limit_stops_before_job_creation():
    from agent_research.guardrails.rate_limit import LocalSubmissionLimit

    now = [0.0]
    guard = LocalSubmissionLimit(clock=lambda: now[0])
    accepted = []
    for _ in range(11):
        if guard.check("owner") is None:
            accepted.append("job")
    assert len(accepted) == 10
    assert guard.check("second-owner") is None
    assert guard.check("owner") == 60
    now[0] = 60
    assert guard.check("owner") is None


def test_redis_submission_limit_uses_an_atomic_expiring_counter():
    from agent_research.guardrails.rate_limit import RedisSubmissionLimit

    invocations = []

    def evaluate(script, count, key, limit, seconds):
        assert "INCR" in script and "EXPIRE" in script
        invocations.append((count, key, limit, seconds))
        return 21

    assert RedisSubmissionLimit(evaluate).check("owner") == 21
    assert invocations == [(1, "agent-research:submit:owner", 10, 60)]


def test_size_limit_applies_under_a_fastapi_mount():
    from agent_research.api.security import ResearchBodyLimit

    sent = []

    async def downstream(scope, receive, send):
        raise AssertionError("The mounted route received an oversized request")

    async def receive():
        return {"type": "http.request", "body": b"x" * 5}

    async def send(message):
        sent.append(message)

    app = ResearchBodyLimit(downstream, max_bytes=4)
    asyncio.run(app({"type": "http", "method": "POST", "path": "/app/api/v1/research",
                     "root_path": "/app", "headers": []}, receive, send))
    assert sent[0]["status"] == 413
