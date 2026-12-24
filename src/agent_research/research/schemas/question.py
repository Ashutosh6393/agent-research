from typing import Annotated, Literal

from pydantic import Field

from .common import ResearchData
from .planning import ResearchRequest


class QuestionRequest(ResearchRequest):
    mode: Literal["auto", "research"] = "auto"

    def as_research(self) -> ResearchRequest:
        return ResearchRequest.model_validate(self.model_dump(exclude={"mode"}))


class QuestionReply(ResearchData):
    """The model's suggestion. The app decides whether the answer may be used."""

    time_sensitive: bool
    disputed: bool
    needs_sources: bool
    unclear: bool
    answer: Annotated[str, Field(max_length=4_000)] | None = None
