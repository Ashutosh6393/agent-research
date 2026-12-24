import logging
from collections.abc import Callable, Mapping
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent_research.research.schemas.common import Count, Money

logger = logging.getLogger(__name__)
Provider = Literal["openai", "xai", "primary", "backup", "fixture", "other"]
Template = Literal["plan/v1", "synthesis/v1", "evidence-review/v1", "claim-review/v1", "follow-up/v1",
                   "action/v1", "other"]
AttemptOutcome = Literal["completed", "failed"]


class ModelRecord(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, extra="ignore")

    provider: Provider
    attempt: Annotated[int, Field(ge=1, strict=True)]
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cost_usd: Money | None = None
    model: str | None = None
    template: Template | None = None
    outcome: AttemptOutcome | None = None
    duration_ms: Count | None = None


class ModelRecorder:
    def __init__(self, sink: Callable[[ModelRecord], None], *, allowed_models: frozenset[str] = frozenset()):
        self.sink = sink
        self.allowed_models = allowed_models

    def record(self, data: Mapping[str, object]) -> None:
        provider = data.get("provider")
        model = data.get("model")
        allowed = {
            key: data[key] for key in ("provider", "attempt", "input_tokens", "output_tokens", "cost_usd",
                                       "template", "outcome", "duration_ms") if key in data
        }
        if provider not in ("openai", "xai", "primary", "backup", "fixture"):
            allowed["provider"] = "other"
        if isinstance(model, str) and model in self.allowed_models:
            allowed["model"] = model
        try:
            record = ModelRecord.model_validate(allowed)
            self.sink(record)
        except ValidationError:
            logger.warning("model_observation_invalid")
        except Exception:
            logger.warning("model_observation_sink_failed")
