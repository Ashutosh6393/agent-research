from decimal import Decimal
from typing import Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, Field, JsonValue

RunOutcome = Literal["completed", "partial", "failed", "timed_out", "canceled"]
SearchStrategy = Literal["broad", "parallel", "targeted"]
JsonRecord = dict[str, JsonValue]


class WorkflowStop(Exception):
    def __init__(self, code: str, *, outcome: RunOutcome = "failed"):
        super().__init__(code)
        self.outcome = outcome


class RunLimits(BaseModel):
    seconds: float = Field(default=180, gt=0, le=180)
    searches: int = Field(default=15, ge=1, le=15)
    pages: int = Field(default=30, ge=1, le=30)
    estimated_call_cost: Decimal = Field(default=Decimal("0.05"), gt=Decimal(0), le=Decimal("0.50"))
    output_tokens: int = Field(default=1200, ge=1, le=1200)


class SearchHit(TypedDict):
    result: JsonRecord
    subquestion_ids: list[str]


class ResearchState(TypedDict):
    format_version: int
    job_id: str
    execution_id: str
    request: JsonRecord
    issues: list[str]
    plan: NotRequired[JsonRecord]
    plan_id: NotRequired[str]
    hits: NotRequired[list[SearchHit]]
    evidence: NotRequired[list[JsonRecord]]
    draft: NotRequired[JsonRecord]
    draft_from_excerpt: NotRequired[bool]
    report: NotRequired[JsonRecord]
    queries: NotRequired[list[JsonRecord]]
    coverage: NotRequired[list[JsonRecord]]
    disagreements: NotRequired[list[JsonRecord]]
    actions: NotRequired[list[JsonRecord]]
    reviews: NotRequired[int]
    reviewed_links: NotRequired[int]
    next_step: NotRequired[Literal["act", "review", "revise", "finish"]]
    rejected_findings: NotRequired[list[JsonRecord]]
    refused_claims: NotRequired[list[list[str]]]
    checked_report: NotRequired[dict[str, Any] | None]
    checked_links: NotRequired[int]
    returned_links: NotRequired[int]
    revisions: NotRequired[int]
    draft_ready: NotRequired[bool]
    base_issues: NotRequired[list[str]]
    edit: NotRequired[JsonRecord]
    sequence: NotRequired[int]
    runtime: NotRequired[JsonRecord]
    unsupported_findings: NotRequired[int]
    full_report: NotRequired[bool]
