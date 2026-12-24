from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from .common import NonBlank, ResearchData
from .evidence import ResearchReport
from .planning import ResearchRequest

EMAIL = r'^[^@\s<>,;:"\\()\[\]]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$'
EmailAddress = Annotated[str, StringConstraints(max_length=254, pattern=EMAIL)]
Decision = Literal["approve", "request_edits", "reject"]


class ResearchSubmission(ResearchRequest):
    require_approval: Annotated[bool, Field(strict=True)] = False
    deliver_to: EmailAddress | None = None

    @property
    def approval(self) -> bool:
        # Sending always needs approval, whatever the caller asked for.
        return self.require_approval or self.deliver_to is not None

    def as_research(self) -> ResearchRequest:
        return ResearchRequest.model_validate(self.model_dump(exclude={"require_approval", "deliver_to"}))


class ReviewRequest(ResearchData):
    draft_version: Annotated[int, Field(ge=1, le=1000, strict=True)]
    decision: Decision
    notes: Annotated[NonBlank, Field(max_length=2_000)] | None = None

    @model_validator(mode="after")
    def check_notes(self) -> Self:
        if (self.notes is not None) != (self.decision == "request_edits"):
            raise ValueError("Notes are required for edits and not allowed otherwise")
        return self


class DraftReview(ResearchData):
    """One draft version and what its owner decided."""

    version: int
    report: ResearchReport
    created_at: datetime
    expires_at: datetime
    edits_applied: bool | None
    decision: str | None
    notes: str | None
