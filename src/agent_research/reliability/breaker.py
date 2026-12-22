from dataclasses import dataclass
from datetime import timedelta
from threading import Lock
from typing import Protocol

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from agent_research.db.models.recovery import BreakerRow


class Breaker(Protocol):
    def acquire(self, provider: str, *, now: float) -> bool: ...
    def failed(self, provider: str, *, now: float) -> None: ...
    def succeeded(self, provider: str) -> None: ...
    def release(self, provider: str) -> None: ...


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


class PostgresProviderBreaker:
    def __init__(self, sessions: sessionmaker[Session], *, threshold: int = 3, cooldown: float = 30):
        self.sessions = sessions
        self.threshold = threshold
        self.cooldown = timedelta(seconds=cooldown)

    @staticmethod
    def _lock(session: Session, provider: str) -> BreakerRow:
        return session.scalars(select(BreakerRow).where(BreakerRow.provider == provider).with_for_update()).one()

    def acquire(self, provider: str, *, now: float) -> bool:
        with self.sessions.begin() as session:
            session.execute(insert(BreakerRow).values(provider=provider, failures=0).on_conflict_do_nothing())
            row = self._lock(session, provider)
            current = session.execute(select(func.clock_timestamp())).scalar_one()
            if row.resume_at is None:
                return True
            if current < row.resume_at or (row.probe_until is not None and current < row.probe_until):
                return False
            row.probe_until = current + max(self.cooldown, timedelta(seconds=30))
            return True

    def failed(self, provider: str, *, now: float) -> None:
        with self.sessions.begin() as session:
            row = self._lock(session, provider)
            row.failures += 1
            if row.probe_until is not None or row.failures >= self.threshold:
                row.resume_at = session.execute(select(func.clock_timestamp())).scalar_one() + self.cooldown
            row.probe_until = None

    def succeeded(self, provider: str) -> None:
        with self.sessions.begin() as session:
            row = self._lock(session, provider)
            row.failures = 0
            row.resume_at = None
            row.probe_until = None

    def release(self, provider: str) -> None:
        with self.sessions.begin() as session:
            self._lock(session, provider).probe_until = None
