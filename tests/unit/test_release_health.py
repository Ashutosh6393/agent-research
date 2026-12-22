from pathlib import Path


def test_stale_worker_is_detected_without_a_provider_call(tmp_path: Path):
    from agent_research.deployment.health import worker_health, write_heartbeat

    heartbeat = tmp_path / "worker.json"
    write_heartbeat(heartbeat, now=lambda: 100.0)
    assert worker_health(heartbeat, now=lambda: 129.0) == "ok"
    assert worker_health(heartbeat, now=lambda: 131.0) == "stale"
    assert worker_health(tmp_path / "missing.json", now=lambda: 129.0) == "unknown"
