from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from agent_research.agent.state import JsonRecord
from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.reliability.journal import ExecutionJournal, RunClaim, StaleClaim, Terminal, UncertainAttempt
from agent_research.research.repositories import ResearchRepository
from agent_research.research.schemas import ResearchReport


@dataclass(frozen=True)
class Delivery:
    owner_id: UUID
    job_id: UUID


class WorkQueue(Protocol):
    def take(self) -> Delivery | None: ...
    def acknowledge(self, delivery: Delivery) -> None: ...
    def defer(self, delivery: Delivery) -> None: ...


class RecoverableInterruption(Exception):
    """The dispatched job can be picked up again after the lease expires."""


TERMINAL_FAILURES: dict[FailureCode, Terminal] = {
    FailureCode.CANCELLED: "canceled",
    FailureCode.DEADLINE: "timed_out",
}


class Work:
    def __init__(self, journal: ExecutionJournal, claim: RunClaim):
        self.journal = journal
        self.claim = claim

    def step(self, key: str, operation: Callable[[], JsonRecord]) -> JsonRecord:
        if not self.journal.renew(self.claim):
            raise ProviderFailure(FailureCode.CANCELLED, operation="model", provider="worker")
        stored = self.journal.read_step(self.claim, key)
        if stored is not None:
            return stored
        result = operation()
        self.journal.save_step(self.claim, key, result)
        return result

    def commit_step(self, key: str, write: Callable[[ResearchRepository], JsonRecord]) -> JsonRecord:
        return self.journal.commit_step(self.claim, key, write)


class ExecutionWorker:
    def __init__(self, queue: WorkQueue, journal: ExecutionJournal,
                 execute: Callable[[Work], tuple[Terminal, ResearchReport | None]]):
        self.queue = queue
        self.journal = journal
        self.execute = execute

    def run_once(self) -> bool:
        delivery = self.queue.take()
        if delivery is None:
            return False
        claim = self.journal.claim(delivery.owner_id, delivery.job_id)
        if claim is None:
            if self.journal.is_terminal(delivery.owner_id, delivery.job_id):
                self.queue.acknowledge(delivery)
            else:
                self.queue.defer(delivery)
            return True

        try:
            try:
                status, report = self.execute(Work(self.journal, claim))
            except ProviderFailure as error:
                status, report = TERMINAL_FAILURES.get(error.code, "failed"), None
            except UncertainAttempt:
                status, report = "failed", None
            self.journal.finish(claim, status, report)
        except (StaleClaim, RecoverableInterruption):
            self.queue.defer(delivery)
        else:
            self.queue.acknowledge(delivery)
        return True
