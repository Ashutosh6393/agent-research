from dataclasses import dataclass
from threading import Lock


@dataclass
class _ProviderState:
    failures: int = 0
    resume_at: float | None = None
    probing: bool = False


class ProviderBreaker:
    def __init__(self, *, threshold: int = 3, cooldown: float = 30):
        self.threshold = threshold
        self.cooldown = cooldown
        self._states: dict[str, _ProviderState] = {}
        self._lock = Lock()

    def acquire(self, provider: str, *, now: float) -> bool:
        with self._lock:
            state = self._states.setdefault(provider, _ProviderState())
            if state.resume_at is None:
                return True
            if now < state.resume_at or state.probing:
                return False
            state.probing = True
            return True

    def failed(self, provider: str, *, now: float) -> None:
        with self._lock:
            state = self._states[provider]
            state.failures += 1
            if state.probing or state.failures >= self.threshold:
                state.resume_at = now + self.cooldown
            state.probing = False

    def succeeded(self, provider: str) -> None:
        with self._lock:
            self._states[provider] = _ProviderState()

    def release(self, provider: str) -> None:
        with self._lock:
            self._states[provider].probing = False
