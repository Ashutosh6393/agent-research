from decimal import Decimal
from typing import Protocol

from .errors import FailureCode, ProviderFailure


class ModelBudget(Protocol):
    def reserve(self, amount: Decimal, *, provider: str, keep: Decimal = Decimal(0)) -> int: ...
    def settle(self, attempt: int, actual: Decimal | None) -> None: ...


class RunBudget:
    def __init__(self, limit: Decimal):
        if not limit.is_finite() or limit <= 0:
            raise ValueError("The model budget must be positive")
        self.limit = limit
        self.reserved = Decimal(0)
        self._attempts: dict[int, Decimal] = {}

    def reserve(self, amount: Decimal, *, provider: str, keep: Decimal = Decimal(0)) -> int:
        if (not amount.is_finite() or amount <= 0 or not keep.is_finite() or keep < 0
                or self.reserved + amount + keep > self.limit):
            raise ProviderFailure(FailureCode.BUDGET, operation="model", provider=provider)
        attempt = len(self._attempts) + 1
        self._attempts[attempt] = amount
        self.reserved += amount
        return attempt

    def settle(self, attempt: int, actual: Decimal | None) -> None:
        current = self._attempts[attempt]
        if actual is not None and actual > current:
            self.reserved += actual - current
            self._attempts[attempt] = actual

    def snapshot(self) -> list[str]:
        return [str(amount) for amount in self._attempts.values()]

    def restore(self, amounts: list[str]) -> None:
        self._attempts = {attempt: Decimal(amount) for attempt, amount in enumerate(amounts, 1)}
        self.reserved = sum(self._attempts.values(), Decimal(0))
