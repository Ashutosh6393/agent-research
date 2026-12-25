import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BeforeValidator, Field, ValidationError, field_validator
from pydantic.json_schema import SkipJsonSchema

from agent_research.research.schemas import Evidence, ResearchClaim
from agent_research.research.schemas.common import NonBlank, ResearchData, retain_valid_model_rows
from agent_research.research.schemas.planning import PlannedQuery

from .reporting import ReportDraft

YEAR = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2}|21[0-9]{2})\b")
PASSAGE_WORD = re.compile(r"[^\W_]+", re.UNICODE)
COMMON_WORDS = frozenset(
    "about after also and are because been before between can could does for from had has have how "
    "into its may more most must needs not other should than that the their them then there these they "
    "this those through was were what when where which who why will with would".split()
)


def passage_terms(text: str) -> set[str]:
    return {word for word in PASSAGE_WORD.findall(text.casefold()) if len(word) >= 3 and word not in COMMON_WORDS}


def named_years(text: str) -> set[str]:
    return set(YEAR.findall(text))


class Assessment(ResearchData):
    evidence_id: UUID
    subquestion_id: NonBlank
    relevance: Literal["unrelated", "background", "direct"]
    credibility: Literal["firsthand", "secondhand", "unknown"]
    origin: NonBlank | None = None

    @field_validator("origin", mode="before")
    @classmethod
    def blank_origin_is_unknown(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value


class Coverage(ResearchData):
    subquestion_id: str
    status: Literal["covered", "missing", "disputed"]
    evidence_ids: list[UUID]


class QuotedEvidence(ResearchData):
    evidence_id: UUID
    quote: NonBlank


def review_number(value: object) -> object:
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 9:
        return int(value)
    return value


ReviewNumber = Annotated[int, BeforeValidator(review_number)]


class NumberedCitation(ResearchData):
    evidence_id: UUID
    sentence: ReviewNumber = Field(ge=1, strict=True)


class ConflictReview(ResearchData):
    subquestion_id: NonBlank
    viewpoints: Annotated[list[QuotedEvidence], Field(min_length=2, max_length=5)]


class EvidenceReview(ResearchData):
    assessments: list[Assessment]
    conflicts: list[ConflictReview] = Field(default_factory=list)

    @field_validator("assessments", mode="before")
    @classmethod
    def keep_valid_assessments(cls, value: object) -> object:
        return retain_valid_model_rows(value, Assessment)

    @field_validator("conflicts", mode="before")
    @classmethod
    def keep_valid_conflicts(cls, value: object) -> object:
        return [] if value is None else retain_valid_model_rows(value, ConflictReview)


class FollowUp(ResearchData):
    queries: list[PlannedQuery] = Field(max_length=30)


class ClaimReview(ResearchData):
    index: ReviewNumber = Field(ge=0, strict=True)
    verdict: Literal["supported", "unsupported", "contradicted", "uncertain"]
    # Older saved replies use this field. Models are not offered it, because filling in both refuses the claim.
    citations: SkipJsonSchema[list[QuotedEvidence | NumberedCitation]] = Field(default_factory=list)
    citation_choices: list[Annotated[ReviewNumber, Field(ge=1, strict=True)]] = Field(default_factory=list)
    answered_subquestion_ids: list[NonBlank] = Field(default_factory=list, max_length=25)

    @field_validator("citations", "citation_choices", "answered_subquestion_ids", mode="before")
    @classmethod
    def empty_optional_array(cls, value: object) -> object:
        return [] if value is None else value


class ClaimReviews(ResearchData):
    reviews: list[ClaimReview] = Field(max_length=25)

    @field_validator("reviews", mode="before")
    @classmethod
    def keep_unambiguous_reviews(cls, value: object) -> object:
        if not isinstance(value, list) or len(value) > 25:
            return value
        valid = []
        invalid_indexes: set[int] = set()
        for row in value:
            try:
                valid.append(ClaimReview.model_validate(row))
            except ValidationError:
                index = review_number(row.get("index")) if isinstance(row, Mapping) else None
                if type(index) is int:
                    invalid_indexes.add(index)
        # A malformed review at the same index cannot hide a conflicting verdict.
        safe = [row for row in valid if row.index not in invalid_indexes]
        return safe or value


def resolve_review_quotes(reviews: list[ClaimReview], sentences: Mapping[UUID, Sequence[str]], *,
                          choices: Mapping[int, Mapping[int, QuotedEvidence]] | None = None) -> list[ClaimReview]:
    resolved = []
    for review in reviews:
        if review.citation_choices:
            options = (choices or {}).get(review.index, {})
            selected = list(dict.fromkeys(review.citation_choices))
            if not review.citations and all(number in options for number in selected):
                review = review.model_copy(update={"citations": [options[number] for number in selected],
                                                   "citation_choices": []})
            resolved.append(review)
            continue
        citations: list[QuotedEvidence | NumberedCitation] = []
        for citation in review.citations:
            if isinstance(citation, NumberedCitation):
                options = sentences.get(citation.evidence_id, ())
                if citation.sentence <= len(options):
                    citation = QuotedEvidence(evidence_id=citation.evidence_id, quote=options[citation.sentence - 1])
            citations.append(citation)
        resolved.append(review.model_copy(update={"citations": citations}))
    return resolved


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def eligible_assessments(evidence: list[Evidence], assessments: list[Assessment]) -> list[Assessment]:
    known = {item.evidence_id: item for item in evidence}
    counts = Counter((row.evidence_id, row.subquestion_id) for row in assessments)
    return [row for row in assessments if row.evidence_id in known
            and row.subquestion_id in known[row.evidence_id].associated_subquestion_ids
            and counts[row.evidence_id, row.subquestion_id] == 1]


def measure_coverage(questions: list[str], evidence: list[Evidence], assessments: list[Assessment],
                     *, disputed: set[str] | None = None,
                     question_years: Mapping[str, set[str]] | None = None) -> list[Coverage]:
    evidence_by_id = {item.evidence_id: item for item in evidence}
    rows = eligible_assessments(evidence, assessments)
    result = []
    for question in questions:
        years = question_years.get(question, set()) if question_years else set()
        origins: set[str] = set()
        texts: set[str] = set()
        sources: set[UUID] = set()
        eligible: list[UUID] = []
        firsthand = False
        for row in rows:
            if row.subquestion_id != question or row.relevance != "direct" or row.origin is None:
                continue
            if row.credibility == "unknown":
                continue
            item = evidence_by_id[row.evidence_id]
            if years and not years <= named_years(item.content):
                continue
            firsthand |= row.credibility == "firsthand"
            origin, excerpt = normalized(row.origin), normalized(item.content)
            if origin in origins or excerpt in texts or item.source_id in sources:
                continue
            origins.add(origin)
            texts.add(excerpt)
            sources.add(item.source_id)
            eligible.append(item.evidence_id)
        status: Literal["covered", "missing", "disputed"] = "missing"
        if disputed and question in disputed:
            status = "disputed"
        elif firsthand or len(eligible) >= 2:
            status = "covered"
        result.append(Coverage(subquestion_id=question, status=status, evidence_ids=eligible))
    return result


def find_quote(quote: QuotedEvidence | NumberedCitation, evidence: dict[UUID, Evidence]) -> bool:
    item = evidence.get(quote.evidence_id)
    return isinstance(quote, QuotedEvidence) and item is not None and normalized(quote.quote) in normalized(item.content)


def filter_claims(draft: ReportDraft, evidence: list[Evidence], reviews: list[ClaimReview], *,
                  rejections: Counter[str] | None = None) -> list[ResearchClaim]:
    return list(verify_claim_reviews(draft, evidence, reviews, rejections=rejections).values())


def verify_claim_reviews(draft: ReportDraft, evidence: list[Evidence], reviews: list[ClaimReview], *,
                         rejections: Counter[str] | None = None) -> dict[int, ResearchClaim]:
    known = {item.evidence_id: item for item in evidence}
    counts = Counter(review.index for review in reviews)
    by_index = {review.index: review for review in reviews if counts[review.index] == 1}
    accepted = {}
    for index, claim in enumerate(draft.findings):
        review = by_index.get(index)
        if review is None:
            reason = "claim_review_missing_or_duplicate"
        elif review.verdict != "supported":
            reason = f"claim_review_{review.verdict}"
        elif review.citation_choices:
            reason = "claim_review_invalid_choice"
        elif not review.citations:
            reason = "claim_review_no_citations"
        else:
            cited = {citation.evidence_id for citation in review.citations}
            if not cited <= (set(claim.evidence_ids) & known.keys()):
                reason = "claim_review_invalid_citations"
            elif not all(find_quote(citation, known) for citation in review.citations):
                reason = "claim_review_quote_mismatch"
            else:
                verified_ids = [key for key in claim.evidence_ids if key in cited]
                accepted[index] = claim.model_copy(update={"evidence_ids": verified_ids})
                continue
        if rejections is not None:
            rejections[reason] += 1
    return accepted
