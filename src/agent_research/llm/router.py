from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ValidationError

from agent_research.agent.nodes.quality import ClaimReviews
from agent_research.guardrails.text import repair_task
from agent_research.reliability.breaker import Breaker, ProviderBreaker
from agent_research.reliability.budget import ModelBudget
from agent_research.reliability.errors import TRANSIENT, FailureCode, ProviderFailure, ReplyFailureReason
from agent_research.reliability.journal import RecoverableInterruption, StaleClaim, UncertainAttempt
from agent_research.reliability.retry import RetryPolicy
from agent_research.research.interfaces import StructuredModelProvider
from agent_research.research.schemas import ModelUsage


@dataclass(frozen=True)
class ModelRoute:
    provider: str
    client: StructuredModelProvider
    estimate: Callable[[str, int], Decimal | None]
    model_id: str | None = None


@dataclass(frozen=True)
class RouteEvent:
    kind: Literal["attempt", "retry", "fallback", "repair", "failure"]
    provider: str
    attempt: int
    code: FailureCode | None = None
    step: str | None = None
    reason: ReplyFailureReason | None = None
    reserved_usd: Decimal | None = None
    output_limit: int | None = None


class ModelRouter:
    def __init__(self, *, primary: ModelRoute, backup: ModelRoute | None = None, retry: RetryPolicy | None = None,
                 breaker: Breaker | None = None, on_event: Callable[[RouteEvent], None] | None = None,
                 allow_recovery: bool = True, final_review: ModelRoute | None = None):
        if backup is not None and primary.provider == backup.provider:
            raise ValueError("Primary and backup must have different provider names")
        self.primary = primary
        self.backup = backup
        self.final_review = final_review
        self.retry = retry or RetryPolicy()
        self.breaker = breaker or ProviderBreaker()
        self.on_event = on_event or (lambda _: None)
        self.allow_recovery = allow_recovery

    def route[Reply: BaseModel](self, task: str, schema: type[Reply], *, deadline: float, budget: ModelBudget,
                               output_tokens: int = 1200, cancelled: Callable[[], bool] = lambda: False,
                               on_usage: Callable[[ModelUsage], None] = lambda _: None,
                               observe: Callable[[RouteEvent], None] = lambda _: None,
                               reserve_for_later: Decimal = Decimal(0),
                               call_seconds: float = 30) -> tuple[Reply, ModelUsage]:
        def record(event: RouteEvent) -> None:
            self.on_event(event)
            observe(event)

        dedicated = self.final_review if schema is ClaimReviews else None
        route = dedicated or self.primary
        kind: Literal["attempt", "retry", "fallback", "repair"] = "attempt"
        initial_task = task
        for count in range(1, 4):
            started = self.retry.clock()
            if cancelled():
                raise ProviderFailure(FailureCode.CANCELLED, operation="model", provider=route.provider)
            if started >= deadline:
                raise ProviderFailure(FailureCode.DEADLINE, operation="model", provider=route.provider)
            if not self.breaker.acquire(route.provider, now=started):
                failure = ProviderFailure(FailureCode.CIRCUIT_OPEN, operation="model", provider=route.provider)
            else:
                try:
                    cost = route.estimate(task, output_tokens)
                    if cost is None:
                        raise ProviderFailure(FailureCode.BUDGET, operation="model", provider=route.provider)
                    attempt = budget.reserve(cost, provider=route.provider, keep=reserve_for_later)
                except Exception:
                    self.breaker.release(route.provider)
                    raise
                record(RouteEvent(kind, route.provider, attempt, step=schema.__name__, reserved_usd=cost,
                                  output_limit=output_tokens))
                try:
                    bounded = getattr(route.client, "generate_limited", None)
                    if bounded is None:
                        raw, usage = route.client.generate_structured(task, schema)
                    else:
                        raw, usage = bounded(task, schema, timeout_seconds=min(call_seconds, deadline - started),
                                             output_tokens=output_tokens)
                    usage = ModelUsage.model_validate(usage).model_copy(update={
                        "provider": route.provider, "attempt": attempt,
                    })
                except ValidationError:
                    failure = ProviderFailure(FailureCode.INVALID_REPLY, operation="model", provider=route.provider,
                                              reason="schema_validation")
                except ProviderFailure as error:
                    failure = error
                except TimeoutError:
                    failure = ProviderFailure(FailureCode.TIMEOUT, operation="model", provider=route.provider)
                except (StaleClaim, UncertainAttempt, RecoverableInterruption):
                    self.breaker.release(route.provider)
                    raise
                except Exception:
                    failure = ProviderFailure(FailureCode.UNKNOWN, operation="model", provider=route.provider)
                else:
                    budget.settle(attempt, usage.cost_usd)
                    on_usage(usage)
                    try:
                        result = schema.model_validate(raw)
                    except ValidationError:
                        failure = ProviderFailure(FailureCode.INVALID_REPLY, operation="model", provider=route.provider,
                                                  reason="schema_validation")
                    else:
                        self.breaker.succeeded(route.provider)
                        if cancelled():
                            raise ProviderFailure(FailureCode.CANCELLED, operation="model", provider=route.provider)
                        if self.retry.clock() >= deadline:
                            raise ProviderFailure(FailureCode.DEADLINE, operation="model", provider=route.provider)
                        return result, usage

                record(RouteEvent("failure", route.provider, attempt, failure.code, step=schema.__name__,
                                  reason=failure.reason))
                if failure.code in TRANSIENT:
                    self.breaker.failed(route.provider, now=self.retry.clock())
                else:
                    self.breaker.release(route.provider)

            if dedicated is not None or not self.allow_recovery or route is self.backup or count == 3:
                raise failure
            if failure.code == FailureCode.INVALID_REPLY and kind == "attempt":
                task = repair_task(initial_task)
                kind = "repair"
                continue
            if (failure.code in TRANSIENT and kind == "attempt"
                    and self.retry.wait_to_retry(failure, deadline=deadline)):
                kind = "retry"
                continue
            if self.backup and failure.code in TRANSIENT | {FailureCode.QUOTA, FailureCode.CIRCUIT_OPEN}:
                if failure.code in TRANSIENT and kind == "attempt":
                    raise failure
                route = self.backup
                task = initial_task
                kind = "fallback"
                continue
            raise failure
        raise AssertionError("Model route exceeded its attempt limit")
