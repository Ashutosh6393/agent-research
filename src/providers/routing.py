"""Account for each attempt through an injected model gateway."""

from collections.abc import Mapping
from functools import partial
from typing import Protocol, runtime_checkable

from src.utils.limits import LimitReached


@runtime_checkable
class ModelGateway(Protocol):
    allow_openai: bool

    def invoke_route(self, provider, messages, *, schema, timeout, max_tokens) -> Mapping[str, object]:
        """Return provider metadata and either output or a normalized error."""
        ...


_XAI_CREDITS_EXHAUSTED = object()


def gateway_reply(gateway: ModelGateway, messages, budget, schema):
    if budget is None:
        raise LimitReached("model_budget_required")
    deadline = budget.clock() + budget.limits.call_seconds
    prompt = budget.fit_prompt(messages)
    output_cap = budget.output_room

    def invoke(provider, prompt, timeout, max_tokens):
        reply = gateway.invoke_route(provider, prompt, schema=schema, timeout=timeout, max_tokens=max_tokens)
        if reply.get("provider") == provider:
            # Only the gateway adapter can supply this normalized credit error.
            if provider == "xai" and reply.get("error") == "credits_exhausted":
                return _XAI_CREDITS_EXHAUSTED
            if not reply.get("error") and "output" in reply:
                return reply["output"]
        raise LimitReached("model_failed")

    provider = budget.state.get("provider", "xai")
    if provider == "openai" and gateway.allow_openai is not True:
        raise LimitReached("xai_credits_exhausted")
    result = budget.model_call(partial(invoke, provider), prompt, fixed_output=output_cap, call_deadline=deadline)
    if result is not _XAI_CREDITS_EXHAUSTED:
        return result
    if gateway.allow_openai is not True:
        raise LimitReached("xai_credits_exhausted")
    budget.state["provider"] = "openai"
    return budget.model_call(partial(invoke, "openai"), prompt, fixed_output=output_cap, call_deadline=deadline)
