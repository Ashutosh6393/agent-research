from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from agent_research.research.schemas.common import NonBlank, ResearchData

MetricStatus = Literal["measured", "not_applicable", "unavailable", "error"]


class ScoreResult(ResearchData):
    status: MetricStatus
    score: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None
    passed_items: Annotated[int, Field(ge=0)] | None = None
    checked_items: Annotated[int, Field(ge=0)] | None = None
    reason: NonBlank | None = None

    @model_validator(mode="after")
    def validate_measurement(self) -> Self:
        if (self.status == "measured") != (self.score is not None):
            raise ValueError("Only a measured result has a score")
        if (self.passed_items is None) != (self.checked_items is None):
            raise ValueError("Measurement counts must be supplied together")
        if self.passed_items is not None and self.checked_items is not None and self.passed_items > self.checked_items:
            raise ValueError("Passing items cannot exceed checked items")
        return self

    @classmethod
    def count(cls, passed: int, checked: int) -> Self:
        return cls(status="measured", score=passed / checked, passed_items=passed, checked_items=checked) if checked else (
            cls(status="not_applicable", passed_items=0, checked_items=0)
        )
