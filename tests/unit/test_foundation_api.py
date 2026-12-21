from fastapi.testclient import TestClient

from agent_research.main import create_app


def test_health_ready_reports_database_failure():
    def unavailable():
        raise RuntimeError("private database details")

    with TestClient(create_app(readiness_probe=unavailable)) as client:
        reply = client.get("/health/ready")
        assert client.get("/health/live").status_code == 200

    assert reply.status_code == 503
    assert reply.json()["error"]["code"] == "database_not_ready"
    assert "private database details" not in reply.text


def test_health_ready_returns_ok_when_probe_passes():
    with TestClient(create_app(readiness_probe=lambda: True)) as client:
        reply = client.get("/health/ready")
    assert reply.status_code == 200
    assert reply.json() == {"status": "ok"}


def test_request_id_appears_on_response_and_safe_log(caplog):
    with caplog.at_level("INFO", logger="agent_research.requests"):
        with TestClient(create_app()) as client:
            reply = client.get("/health/live?token=private-marker", headers={"X-Request-ID": "test-123"})
    assert reply.headers["X-Request-ID"] == "test-123"
    record = next(entry for entry in caplog.records if entry.getMessage() == "request_completed")
    assert record.__dict__["request_id"] == "test-123"
    assert record.__dict__["status_code"] == 200
    assert "private-marker" not in repr(record.__dict__)


def test_invalid_request_id_is_replaced_and_error_keeps_new_id():
    with TestClient(create_app()) as client:
        reply = client.get("/missing", headers={"X-Request-ID": "invalid id"})
    assert reply.status_code == 404
    assert reply.headers["X-Request-ID"] != "invalid id"
    assert reply.json()["request_id"] == reply.headers["X-Request-ID"]
    assert reply.json()["error"]["code"] == "not_found"
