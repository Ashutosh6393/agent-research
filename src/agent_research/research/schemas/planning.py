from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import (
    Field, ValidationError, ValidationInfo, ValidatorFunctionWrapHandler, field_validator, model_validator,
)

from .common import Money, NonBlank, ResearchData

MAX_QUERY_LENGTH = 5_000
MAX_ITERATIONS = 3
MAX_BUDGET_USD = Decimal("0.50")


class ResearchRequest(ResearchData):
    query: Annotated[NonBlank, Field(max_length=MAX_QUERY_LENGTH)]
    depth: Literal["quick", "standard", "deep"] = "standard"
    output_format: Literal["markdown", "json"] = "markdown"
    max_iterations: int = Field(default=MAX_ITERATIONS, strict=True, ge=1, le=MAX_ITERATIONS, validate_default=True)
    max_budget_usd: Money = Field(default=MAX_BUDGET_USD, gt=Decimal(0), le=MAX_BUDGET_USD, validate_default=True)

    @field_validator("query", "max_iterations", "max_budget_usd", mode="after")
    @classmethod
    def check_deployment_limit(cls, value: str | int | Decimal, info: ValidationInfo):
        limits = info.context or {}
        match info.field_name, value:
            case "query", str():
                exceeds_limit = len(value) > limits.get("max_query_length", MAX_QUERY_LENGTH)
            case "max_iterations", int():
                exceeds_limit = value > limits.get("max_iterations", MAX_ITERATIONS)
            case "max_budget_usd", Decimal():
                exceeds_limit = value > limits.get("max_budget_usd", MAX_BUDGET_USD)
            case _:
                return value
        if exceeds_limit:
            raise ValueError("Value exceeds the deployment limit")
        return value


class SubQuestion(ResearchData):
    id: NonBlank
    question: NonBlank
    priority: Literal["low", "normal", "high"] | None = None
    expected_coverage: NonBlank | None = None


class PlannedQuery(ResearchData):
    subquestion_id: NonBlank
    query: NonBlank


class ResearchPlan(ResearchData):
    objective: NonBlank
    sub_questions: Annotated[list[SubQuestion], Field(min_length=1)]
    search_queries: list[PlannedQuery]
    priority: Literal["low", "normal", "high"] = "normal"
    expected_source_types: list[NonBlank] = Field(default_factory=list)
    # A search for published papers. The app moves it into the search queries before saving the plan.
    paper_query: PlannedQuery | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("paper_query", mode="wrap")
    @classmethod
    def ignore_unusable_paper_query(cls, value: object, handler: ValidatorFunctionWrapHandler) -> object:
        try:
            return handler(value)
        except ValidationError:
            return None

    @model_validator(mode="after")
    def check_query_links(self) -> Self:
        ids = {question.id for question in self.sub_questions}
        if len(ids) != len(self.sub_questions):
            raise ValueError("Subquestion IDs must be unique")
        if any(query.subquestion_id not in ids for query in self.search_queries):
            raise ValueError("Each query must point to a subquestion in the plan")
        if self.paper_query is not None and self.paper_query.subquestion_id not in ids:
            self.paper_query = None
        return self
