from collections.abc import Callable
from time import perf_counter

from pydantic import BaseModel

from agent_research.research.schemas import ModelUsage

from .runtime import observer

TEMPLATES = {
    "ResearchPlan": "plan/v1", "ReportDraft": "synthesis/v1", "EvidenceReview": "evidence-review/v1",
    "ClaimReviews": "claim-review/v1", "FollowUp": "follow-up/v1", "ActionProposal": "action/v1",
}


def observe_model[Reply: BaseModel](
    provider: str, attempt: int, schema: type[Reply], call: Callable[[], tuple[Reply, ModelUsage]], *,
    allowed_model: str | None = None,
) -> tuple[Reply, ModelUsage]:
    telemetry = observer()
    with telemetry.span("provider.model", provider=provider, attempt=attempt) as span:
        event: dict[str, object] = {"provider": provider, "attempt": attempt,
                                    "template": TEMPLATES.get(schema.__name__, "other")}
        started = perf_counter()
        try:
            reply, usage = call()
        except Exception:
            telemetry.model({**event, "outcome": "failed", "duration_ms": round((perf_counter() - started) * 1000)})
            raise
        span.set(outcome="completed")
        telemetry.model({**event, "outcome": "completed", "model": usage.model,
                         "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                         "cost_usd": usage.cost_usd, "duration_ms": round((perf_counter() - started) * 1000)},
                        allowed_model=allowed_model)
        return reply, usage
