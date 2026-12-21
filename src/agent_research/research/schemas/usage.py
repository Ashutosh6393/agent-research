from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import Field, model_validator

from .common import Count, Money, NonBlank, ResearchData, Timestamp


class ExecutionMetadata(ResearchData):
    execution_id: UUID
    started_at: Timestamp
    completed_at: Timestamp | None = None
    iteration_count: Count = 0
    total_tokens: Count | None = None
    estimated_cost: Money | None = None
    search_count: Count = 0
    extraction_count: Count = 0
    retry_count: Count = 0
    fallback_count: Count = 0
    model_versions: dict[NonBlank, NonBlank] = Field(default_factory=dict)
    execution_status: Literal["running", "completed", "partial", "timed_out", "failed", "canceled"]

    @model_validator(mode="after")
    def check_times(self) -> Self:
        if self.completed_at is not None:
            if self.execution_status == "running":
                raise ValueError("A running execution cannot have a completion time")
            if self.completed_at < self.started_at:
                raise ValueError("Completion cannot come before the start")
        return self


class ModelUsage(ResearchData):
    provider: NonBlank
    model: NonBlank
    attempt: Annotated[int, Field(ge=1, strict=True)]
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cost_usd: Money | None = None
