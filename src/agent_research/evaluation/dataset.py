import json
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AnyHttpUrl, Field, model_validator

from agent_research.research.schemas.common import NonBlank, ResearchData
from agent_research.research.schemas.evidence import InternalUrl

from .leap_year import LeapYearFact

Profile = Literal["fast", "full"]
Family = Literal["technical", "comparison", "science", "business", "conflict", "gap", "time"]
DEFAULT_DATASET = Path(__file__).with_name("data") / "research-v1.json"


class ReviewedPassage(ResearchData):
    url: AnyHttpUrl | InternalUrl
    passage: NonBlank


class Reference(ReviewedPassage):
    id: NonBlank
    title: NonBlank
    origin: NonBlank
    suitable: bool = True
    reviewed_alternatives: list[ReviewedPassage] = Field(default_factory=list)


class ExpectedFinding(ResearchData):
    id: NonBlank
    topic: NonBlank
    statement: NonBlank
    aliases: list[NonBlank] = Field(default_factory=list)
    references: Annotated[list[NonBlank], Field(min_length=1)]
    required: bool = True
    supporting_references: list[NonBlank] = Field(default_factory=list)
    leap_year: LeapYearFact | None = None
    gregorian_leap_rule: bool = False


class EvaluationCase(ResearchData):
    id: NonBlank
    family: Family
    question: NonBlank
    fast: bool = False
    sources: list[Reference]
    findings: list[ExpectedFinding]
    gaps: dict[NonBlank, NonBlank] = Field(default_factory=dict)
    disputed_topics: list[NonBlank] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_references(self) -> Self:
        ids = {source.id for source in self.sources}
        if len(ids) != len(self.sources) or len({item.id for item in self.findings}) != len(self.findings):
            raise ValueError("Source and finding IDs must be unique within a case")
        if len({str(source.url) for source in self.sources}) != len(self.sources):
            raise ValueError("Source URLs must be unique within a case")
        if any(not ids.issuperset([*item.references, *item.supporting_references]) for item in self.findings):
            raise ValueError("Each finding reference must name a source in the case")
        topics = {item.topic for item in self.findings}
        if set(self.gaps) & topics or not (topics or self.gaps):
            raise ValueError("Expected gaps and findings must name distinct topics")
        if any(sum(item.topic == topic for item in self.findings) < 2 for topic in self.disputed_topics):
            raise ValueError("A dispute must have at least two expected views")
        return self


class EvaluationDataset(ResearchData):
    version: NonBlank
    cases: Annotated[list[EvaluationCase], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_cases(self) -> Self:
        if len({case.id for case in self.cases}) != len(self.cases):
            raise ValueError("Case IDs must be unique")
        return self

    def select(self, profile: Profile) -> list[EvaluationCase]:
        return [case for case in self.cases if profile == "full" or case.fast]


def load_dataset(path: Path = DEFAULT_DATASET) -> EvaluationDataset:
    return EvaluationDataset.model_validate(json.loads(path.read_text(encoding="utf-8")))
