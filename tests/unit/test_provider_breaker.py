from concurrent.futures import ThreadPoolExecutor


def test_only_one_probe_runs_after_cooldown():
    from agent_research.reliability.breaker import ProviderBreaker

    breaker = ProviderBreaker()
    for _ in range(3):
        assert breaker.acquire("openai", now=0)
        breaker.failed("openai", now=0)
    assert not breaker.acquire("openai", now=29)
    with ThreadPoolExecutor(max_workers=2) as pool:
        probes = list(pool.map(lambda _: breaker.acquire("openai", now=30), range(2)))
    assert sorted(probes) == [False, True]
    breaker.succeeded("openai")
    assert breaker.acquire("openai", now=31)
