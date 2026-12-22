from collections.abc import Callable
from random import uniform
from time import monotonic, sleep

from .errors import TRANSIENT, FailureCode, Operation, ProviderFailure


def random_delay(maximum: float) -> float:
    return uniform(0, maximum)


class RetryPolicy:
    def __init__(self, *, clock: Callable[[], float] = monotonic, sleep: Callable[[float], None] = sleep,
                 jitter: Callable[[float], float] = random_delay):
        self.clock = clock
        self.sleep = sleep
        self.jitter = jitter

    def wait_to_retry(self, failure: ProviderFailure, *, deadline: float, retry_number: int = 1) -> bool:
        ceiling = min(4.0, 0.5 * 2 ** min(max(retry_number - 1, 0), 3))
        delay = max(0.0, min(ceiling, self.jitter(ceiling)), failure.retry_after or 0.0)
        if self.clock() + delay >= deadline:
            return False
        self.sleep(delay)
        return self.clock() < deadline

    def run[Result](self, operation: Callable[[], Result], *, deadline: float, kind: Operation = "model",
                    provider: str = "unknown") -> Result:
        if self.clock() >= deadline:
            raise ProviderFailure(FailureCode.DEADLINE, operation=kind, provider=provider)
        try:
            return operation()
        except ProviderFailure as failure:
            if failure.code not in TRANSIENT or not self.wait_to_retry(failure, deadline=deadline):
                raise
        return operation()
