"""List prices for one million tokens, read from the official OpenAI and xAI pages on 2026-12-25."""

from decimal import Decimal
from typing import NamedTuple

MILLION = Decimal(1_000_000)


class Price(NamedTuple):
    sent: Decimal
    cached: Decimal
    received: Decimal
    # A prompt this long costs double for every token in the call.
    long_prompt: int | None = None


PRICES = {
    "gpt-5.4-mini": Price(Decimal("0.75"), Decimal("0.075"), Decimal("4.50")),
    "gpt-4o-mini": Price(Decimal("0.15"), Decimal("0.075"), Decimal("0.60")),
    "grok-4.3": Price(Decimal("1.25"), Decimal("0.20"), Decimal("2.50"), long_prompt=200_000),
}


def model_cost(model: str, sent: int | None, received: int | None, cached: int | None) -> Decimal | None:
    """Work out the cost of one call. A model without a known price has no cost, not a cost of zero."""
    price = PRICES.get(model.rpartition("/")[2])
    if price is None or sent is None or received is None:
        return None
    reused = min(max(cached or 0, 0), sent)
    cost = ((sent - reused) * price.sent + reused * price.cached + received * price.received) / MILLION
    return cost * 2 if price.long_prompt is not None and sent >= price.long_prompt else cost
