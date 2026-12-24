from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import Field, model_validator

from .common import Count, Money, NonBlank, ResearchData, Timestamp


class ResearchQualityCounts(ResearchData):
    covered_questions: Count
    expected_questions: Count
    valid_citations: Count
    checked_citations: Count
    unsupported_findings: Count


class ExecutionMetadata(ResearchData):
    execution_id: UUID
    started_at: Timestamp
    completed_at: Timestamp | None = None
    iteration_count: Count = 0
    total_tokens: Count | None = None
    estimated_cost: Money | None = None
    search_count: Count = 0
    extraction_count: Count = 0
    search_successes: Count | None = None
    extraction_successes: Count | None = None
    quality_counts: ResearchQualityCounts | None = None
    retry_count: Count = 0
    fallback_count: Count = 0
    # Only the action workflow sets these. Other records keep the form they had before.
    action_count: Count | None = Field(default=None, exclude_if=lambda value: value is None)
    revision_count: Count | None = Field(default=None, exclude_if=lambda value: value is None)
    model_versions: dict[NonBlank, NonBlank] = Field(default_factory=dict)
    execution_status: Literal["running", "awaiting_approval", "completed", "partial", "timed_out", "failed",
                              "canceled", "rejected", "expired"]

    @model_validator(mode="after")
    def check_times(self) -> Self:
        if self.completed_at is not None:
            if self.execution_status in {"running", "awaiting_approval"}:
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
