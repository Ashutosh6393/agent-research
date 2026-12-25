from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

from pydantic import AnyHttpUrl, AnyUrl, Field, UrlConstraints, field_validator, model_validator

from .common import NonBlank, ResearchData, Score, Timestamp


class SearchResult(ResearchData):
    title: NonBlank
    url: AnyHttpUrl
    snippet: str
    provider: NonBlank
    published_at: Timestamp | None = None
    retrieved_at: Timestamp


InternalUrl = Annotated[AnyUrl, UrlConstraints(allowed_schemes=["document", "calculation"], host_required=True)]


class SourceLink(ResearchData):
    source_id: UUID
    canonical_url: AnyHttpUrl | InternalUrl


class DocumentDetails(ResearchData):
    kind: Literal["document"] = "document"
    document_id: NonBlank
    version: NonBlank
    access: Literal["listed_owners"] = "listed_owners"


class CalculationDetails(ResearchData):
    kind: Literal["calculation"] = "calculation"
    operation: NonBlank
    inputs: list[NonBlank]
    unit: NonBlank | None = None
    output: NonBlank


class Source(SourceLink):
    source_id: UUID = Field(default_factory=uuid4)
    title: NonBlank
    domain: NonBlank | None = None
    extracted_content: NonBlank | None = None
    content_hash: NonBlank | None = None
    publication_date: Timestamp | None = None
    retrieval_timestamp: Timestamp
    extraction_status: Literal["pending", "success", "failed"]
    # Web sources leave this field out, so records saved before it existed keep the same form.
    details: Annotated[DocumentDetails | CalculationDetails, Field(discriminator="kind")] | None = Field(
        default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def check_extraction(self) -> Self:
        if self.extraction_status == "success" and not (self.extracted_content and self.content_hash):
            raise ValueError("Successful extraction needs text and its content hash")
        kind = self.canonical_url.scheme if self.canonical_url.scheme in {"document", "calculation"} else None
        if kind != (self.details.kind if self.details else None):
            raise ValueError("Source details must match the URL")
        host = self.canonical_url.host
        if self.domain is not None and self.domain != host:
            raise ValueError("Domain must match the URL")
        self.domain = host
        return self


class Evidence(ResearchData):
    evidence_id: UUID = Field(default_factory=uuid4)
    source_id: UUID
    content: NonBlank
    relevance_score: Score | None = None
    credibility_score: Score | None = None
    associated_subquestion_ids: Annotated[list[NonBlank], Field(min_length=1)]


class ResearchClaim(ResearchData):
    statement: NonBlank
    evidence_ids: Annotated[list[UUID], Field(min_length=1)]
    confidence: Score
    limitations: list[NonBlank] = Field(default_factory=list)
    # Where the finding belongs in a full report. Left out when unset, so older reports keep the same form.
    part: Literal["answer", "detail", "conclusion"] | None = Field(default=None, exclude_if=lambda value: value is None)
    subquestion_id: NonBlank | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("part", mode="before")
    @classmethod
    def ignore_unknown_part(cls, value: object) -> object:
        return value if value in ("answer", "detail", "conclusion") else None

    @field_validator("subquestion_id", mode="before")
    @classmethod
    def ignore_unusable_subquestion(cls, value: object) -> object:
        return value if isinstance(value, str) and value.strip() else None


class ReportSection(ResearchData):
    subquestion_id: NonBlank
    heading: NonBlank


class ComparisonTable(ResearchData):
    headings: Annotated[list[NonBlank], Field(min_length=1)]
    rows: list[list[str]]

    @model_validator(mode="after")
    def check_row_lengths(self) -> Self:
        if any(len(row) != len(self.headings) for row in self.rows):
            raise ValueError("Each row must match the number of headings")
        return self


class Viewpoint(ResearchData):
    statement: NonBlank
    evidence_ids: Annotated[list[UUID], Field(min_length=1)]


class Disagreement(ResearchData):
    subquestion_id: NonBlank
    viewpoints: Annotated[list[Viewpoint], Field(min_length=2)]


class ReadingItem(ResearchData):
    """A page worth opening. The summary is missing when it could not be checked against the page."""
    source_id: UUID
    summary: NonBlank | None = None


class ResearchReport(ResearchData):
    title: NonBlank
    executive_summary: NonBlank
    methodology: NonBlank
    key_findings: list[ResearchClaim]
    comparison_tables: list[ComparisonTable] = Field(default_factory=list)
    limitations: list[NonBlank] = Field(default_factory=list)
    sources: list[UUID]
    conclusion: NonBlank
    disagreements: list[Disagreement] = Field(default_factory=list)
    sections: list[ReportSection] = Field(default_factory=list, exclude_if=lambda value: not value)
    reading: list[ReadingItem] = Field(default_factory=list, exclude_if=lambda value: not value)
