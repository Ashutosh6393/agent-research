from collections.abc import Callable
from math import ceil
from threading import Lock
from time import monotonic
from typing import Protocol

RedisEval = Callable[[str, int, str, int, int], object]


class SubmissionLimit(Protocol):
    def check(self, owner: str) -> int | None: ...


class LocalSubmissionLimit:
    """Use a clock controlled by the offline tests."""

    def __init__(self, *, limit: int = 10, seconds: int = 60, clock: Callable[[], float] = monotonic):
        self.limit, self.seconds, self.clock = limit, seconds, clock
        self._buckets: dict[str, tuple[int, float]] = {}
        self._lock = Lock()

    def check(self, owner: str) -> int | None:
        with self._lock:
            now = self.clock()
            count, expires = self._buckets.get(owner, (0, now))
            if expires <= now:
                count, expires = 0, now + self.seconds
            if count >= self.limit:
                return max(1, ceil(expires - now))
            self._buckets[owner] = (count + 1, expires)
            return None


SUBMISSION_SCRIPT = """
local count = redis.call('INCR', KEYS[1])
if count == 1 or redis.call('TTL', KEYS[1]) < 0 then
    redis.call('EXPIRE', KEYS[1], ARGV[2])
end
if count <= tonumber(ARGV[1]) then return 0 end
return math.max(1, redis.call('TTL', KEYS[1]))
"""


class RedisSubmissionLimit:
    def __init__(self, evaluate: RedisEval, *, limit: int = 10, seconds: int = 60):
        self.evaluate, self.limit, self.seconds = evaluate, limit, seconds

    def check(self, owner: str) -> int | None:
        delay = self.evaluate(SUBMISSION_SCRIPT, 1, f"agent-research:submit:{owner}", self.limit, self.seconds)
        if not isinstance(delay, int) or isinstance(delay, bool) or not 0 <= delay <= self.seconds:
            raise ValueError("Invalid rate limit reply")
        return delay or None
