"""Account for each attempt through an injected model gateway."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Protocol, runtime_checkable

from src.utils.limits import LimitReached
from src.utils.states import parse_model


@runtime_checkable
class ModelGateway(Protocol):
    allow_openai: bool

    def invoke_route(self, provider, messages, *, schema, timeout, max_tokens) -> Mapping[str, object]:
        """Return provider metadata and either output or a normalized error."""
        ...


@dataclass(frozen=True)
class _RouteFailure:
    reason: str


_SAFE_ERRORS = {
    "invalid_api_key": "model_auth_failed",
    "access_denied": "model_access_denied",
    "invalid_request": "model_invalid_request",
    "safety_denied": "model_safety_denied",
}


def gateway_reply(gateway: ModelGateway, messages, budget, schema):
    if budget is None:
        raise LimitReached("model_budget_required")
    deadline = budget.clock() + budget.limits.call_seconds
    prompt = budget.fit_prompt(messages)
    output_cap = budget.output_room

    def invoke(provider, prompt, timeout, max_tokens):
        reply = gateway.invoke_route(provider, prompt, schema=schema, timeout=timeout, max_tokens=max_tokens)
        failed = "openai_backup_failed" if provider == "openai" else "model_failed"
        if not isinstance(reply, Mapping) or reply.get("provider") != provider:
            return _RouteFailure(failed)
        error = reply.get("error")
        if not error and reply.get("output") is not None:
            return reply["output"]
        if provider == "xai" and error in ("credits_exhausted", "billing_unclear"):
            # These labels come from the trusted connection, never the reply text.
            return _RouteFailure(f"xai_{error}")
        return _RouteFailure(_SAFE_ERRORS.get(error, failed) if isinstance(error, str) else failed)

    def send(provider, number):
        before = budget.state["used"].copy()
        reason = None
        reported_tokens = None
        try:
            result = budget.model_call(partial(invoke, provider), prompt, fixed_output=output_cap, call_deadline=deadline)
            if isinstance(result, _RouteFailure):
                reason = result.reason
                return result
            raw = result.get("raw") if isinstance(result, dict) else result
            metadata = getattr(raw, "usage_metadata", None)
            if isinstance(metadata, dict) and type(metadata.get("output_tokens")) is int and metadata["output_tokens"] >= 0:
                reported_tokens = metadata["output_tokens"]
            if schema is None:
                return result
            if isinstance(result, dict) and "raw" in result:
                result = None if result.get("parsing_error") else result.get("parsed")
            try:
                return parse_model(schema, result)
            except (TypeError, ValueError):
                raise LimitReached("model_output_invalid") from None
        except LimitReached as error:
            reason = str(error)
            if provider == "openai" and reason in {"model_failed", "model_timeout"}:
                reason = "openai_backup_failed"
            raise LimitReached(reason) from None
        finally:
            record = getattr(gateway, "record_route", None)
            used = budget.state["used"]
            if callable(record) and used["model_calls"] > before["model_calls"]:
                if number == 2:
                    record("model_switch", task=budget.task, provider="openai", reason="xai_credits_exhausted")
                record("model_attempt", task=budget.task, provider=provider, reason=reason, attempt=number,
                       usage={key: used[key] - before[key] for key in ("model_calls", "prompt_bytes", "output_tokens")},
                       reported_output_tokens=reported_tokens, cost=None)

    mode = getattr(gateway, "route_mode", "xai-first")
    if mode not in ("xai-first", "openai-only"):
        raise LimitReached("model_route_invalid")
    provider = "openai" if mode == "openai-only" else budget.state.get("provider", "xai")
    if provider == "openai" and gateway.allow_openai is not True:
        raise LimitReached("openai_not_allowed")
    result = send(provider, 1)
    if not isinstance(result, _RouteFailure):
        return result
    if result.reason != "xai_credits_exhausted":
        raise LimitReached(result.reason)
    if gateway.allow_openai is not True:
        raise LimitReached("xai_credits_exhausted")
    budget.state["provider"] = "openai"
    result = send("openai", 2)
    if isinstance(result, _RouteFailure):
        raise LimitReached(result.reason)
    return result
