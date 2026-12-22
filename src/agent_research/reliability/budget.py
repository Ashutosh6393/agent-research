from decimal import Decimal
from typing import Protocol

from .errors import FailureCode, ProviderFailure


class ModelBudget(Protocol):
    def reserve(self, amount: Decimal, *, provider: str) -> int: ...
    def settle(self, attempt: int, actual: Decimal | None) -> None: ...


class RunBudget:
    def __init__(self, limit: Decimal):
        if not limit.is_finite() or limit <= 0:
            raise ValueError("The model budget must be positive")
        self.limit = limit
        self.reserved = Decimal(0)
        self._attempts: dict[int, Decimal] = {}

    def reserve(self, amount: Decimal, *, provider: str) -> int:
        if not amount.is_finite() or amount <= 0 or self.reserved + amount > self.limit:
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
