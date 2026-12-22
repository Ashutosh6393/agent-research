from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from uuid import UUID

from agent_research.research.schemas import Evidence, ResearchClaim
from agent_research.research.schemas.evidence import Viewpoint


@dataclass(frozen=True)
class Citations:
    valid_references: int
    checked_references: int
    supported_claims: int
    unsupported_claims: int


def normalize_statement(value: str) -> str:
    return " ".join(value.casefold().split()).rstrip(".")


def check_citations(claims: Iterable[ResearchClaim | Viewpoint], evidence: Mapping[UUID, Evidence],
                    references: Mapping[str, Set[UUID]]) -> Citations:
    support = {normalize_statement(statement): keys for statement, keys in references.items()}
    valid = checked = accepted = rejected = 0
    for claim in claims:
        keys = set(claim.evidence_ids)
        checked += len(keys)
        valid += sum(key in evidence for key in keys)
        allowed = support.get(normalize_statement(claim.statement), frozenset())
        if keys and keys <= allowed and all(key in evidence for key in keys):
            accepted += 1
        else:
            rejected += 1
    return Citations(valid, checked, accepted, rejected)
