"""The cost comes from token counts and list prices, and is never guessed."""

from decimal import Decimal

import pytest

from agent_research.frontend.text import cost_text
from agent_research.llm.prices import model_cost


@pytest.mark.parametrize(("model", "tokens", "cost"), [
    ("openai/gpt-5.4-mini", (1_000_000, 0, 0), "0.75"),
    ("openai/gpt-5.4-mini", (1_000_000, 1_000_000, 0), "5.25"),
    ("openai/gpt-5.4-mini", (1_000_000, 0, 1_000_000), "0.075"),
    ("openai/gpt-4o-mini", (1_000_000, 1_000_000, 0), "0.75"),
    ("grok/grok-4.3", (100_000, 100_000, 0), "0.375"),
    ("xai/grok-4.3", (200_000, 100_000, 0), "1"),
])
def test_cost_uses_the_list_price(model, tokens, cost):
    sent, received, cached = tokens
    assert model_cost(model, sent, received, cached) == Decimal(cost)


@pytest.mark.parametrize(("model", "sent", "received"), [
    ("openai/new-model", 10, 10), ("openai/gpt-5.4-mini", None, 10), ("openai/gpt-5.4-mini", 10, None)])
def test_an_unknown_price_or_token_count_stays_unknown(model, sent, received):
    assert model_cost(model, sent, received, None) is None


@pytest.mark.parametrize(("cost", "text"), [
    (None, None),
    ({"usd": "0.0812345", "calls": 10, "unpriced_calls": 0}, "Model cost: about $0.081"),
    ({"usd": "0.0812345", "calls": 10, "unpriced_calls": 1}, "Model cost: at least $0.081"),
    ({"usd": "0.0002", "calls": 1, "unpriced_calls": 0}, "Model cost: under $0.001"),
    ({"usd": "0", "calls": 3, "unpriced_calls": 3}, "Model cost: unknown"),
])
def test_cost_is_shown_in_plain_words(cost, text):
    assert cost_text(cost) == text


def test_a_live_reply_carries_its_cost():
    from types import SimpleNamespace

    from pydantic import SecretStr

    from agent_research.llm.openai import ConfiguredOpenAIProvider
    from agent_research.research.schemas import ResearchPlan

    plan = ResearchPlan.model_validate({"objective": "Check", "search_queries": [],
                                        "sub_questions": [{"id": "q1", "question": "What?"}]})
    raw = SimpleNamespace(additional_kwargs={}, usage_metadata={
        "input_tokens": 1000, "output_tokens": 100, "input_token_details": {"cache_read": 400}})
    chain = SimpleNamespace(invoke=lambda messages: {"raw": raw, "parsed": plan})
    model = SimpleNamespace(with_structured_output=lambda schema, **options: chain)
    provider = ConfiguredOpenAIProvider("openai/gpt-5.4-mini", SecretStr("fixture"), lambda **options: model, None)
    _, usage = provider.generate_structured("Check", ResearchPlan)
    assert usage.cost_usd == Decimal("0.00093")
