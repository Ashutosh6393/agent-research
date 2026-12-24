"""Send an approved report. Only a local stand-in exists. Real email needs its own approval."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol
from uuid import UUID

RecipientRule = Callable[[UUID, str], bool]


class DeliveryRefused(Exception):
    """The provider definitely did not send the message."""


class ReportSender(Protocol):
    def send(self, key: str, recipient: str, subject: str, body: str) -> str:
        """Send once and return a receipt. Any error other than DeliveryRefused leaves the result unknown."""
        ...

    def find(self, key: str) -> str | None:
        """Return the receipt of an earlier send with this key, if the provider recorded one."""
        ...


@dataclass(frozen=True)
class SentMessage:
    key: str
    recipient: str
    subject: str
    body: str


class LocalOutbox:
    """Keep messages in memory. The options copy the ways a real provider can fail."""

    def __init__(self, *, fails: Literal["timeout", "refused", "crash"] | None = None, delivers: bool = True,
                 lookup_fails: bool = False):
        self.fails, self.delivers, self.lookup_fails = fails, delivers, lookup_fails
        self.sent: list[SentMessage] = []
        self.attempts = 0

    def send(self, key: str, recipient: str, subject: str, body: str) -> str:
        self.attempts += 1
        if self.delivers:
            self.sent.append(SentMessage(key, recipient, subject, body))
        if self.fails == "timeout":
            raise TimeoutError
        if self.fails == "refused":
            raise DeliveryRefused
        if self.fails == "crash":
            raise KeyboardInterrupt
        return f"local-{key}"

    def find(self, key: str) -> str | None:
        if self.lookup_fails:
            raise TimeoutError
        return f"local-{key}" if any(row.key == key for row in self.sent) else None
