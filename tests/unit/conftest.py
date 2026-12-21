import socket
import sys

import pytest


@pytest.fixture(autouse=True)
def prepare_windows_event_loop(monkeypatch):
    if sys.platform != "win32" or socket.socketpair.__name__ != "_fallback_socketpair":
        yield
        return

    # Windows creates the event loop's wakeup pair over loopback. Open it
    # before the test blocks connections, and leave that block in place.
    original_socketpair = socket.socketpair
    pair = original_socketpair()
    pending = [pair]

    def socketpair(*args, **kwargs):
        if pending and not args and not kwargs:
            return pending.pop()
        return original_socketpair(*args, **kwargs)

    monkeypatch.setattr(socket, "socketpair", socketpair)
    try:
        yield
    finally:
        for sock in pair:
            sock.close()
