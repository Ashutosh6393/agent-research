from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints


SourceId = Annotated[str, StringConstraints(pattern=r"^A[1-9]\d*-S[1-9]\d*$")]
ClaimId = Annotated[str, StringConstraints(pattern=r"^C[1-9]\d*$")]
EvidenceId = Annotated[str, StringConstraints(pattern=r"^E[1-9]\d*$")]


class SearchQuery(BaseModel):
    search_query: str = Field(description="Search query for retrieval.")


class EvidenceReply(BaseModel):
    source_id: SourceId
    quote: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class ClaimTextReply(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]


class ClaimReply(ClaimTextReply):
    # Check references one at a time so a broken link leaves the claim visible as a gap.
    evidence: list[object] = Field(default_factory=list)


class StructuredClaimReply(ClaimTextReply):
    evidence: list[EvidenceReply] = Field(default_factory=list)


class VerdictReply(BaseModel):
    claim_id: ClaimId
    evidence_id: EvidenceId
    verdict: Literal["supports", "contradicts", "unresolved"]
    conflicts_with: list[ClaimId] = Field(default_factory=list)


class ClaimBatch(BaseModel):
    claims: list[StructuredClaimReply] = Field(max_length=16)


class VerdictBatch(BaseModel):
    verdicts: list[VerdictReply]
