import os
import socket

from fastapi.testclient import TestClient


def test_health_live_starts_without_provider_keys(monkeypatch):
    for name in tuple(os.environ):
        if name.upper().endswith("_API_KEY"):
            monkeypatch.delenv(name)

    def block_network(*args, **kwargs):
        raise AssertionError("The health check must not use the network")

    monkeypatch.setattr(socket, "getaddrinfo", block_network)
    monkeypatch.setattr(socket.socket, "connect", block_network)
    monkeypatch.setattr(socket.socket, "connect_ex", block_network)

    from agent_research.main import create_app

    # The test client calls the app in this process, with no listening server.
    with TestClient(create_app()) as client:
        response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
