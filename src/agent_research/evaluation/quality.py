import re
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


def supported_parts(claim: ResearchClaim | Viewpoint, evidence: Mapping[UUID, Evidence],
                    references: Mapping[str, Set[UUID]]) -> tuple[str, ...]:
    keys = set(claim.evidence_ids)
    if not keys or not keys <= evidence.keys():
        return ()
    full = normalize_statement(claim.statement)
    if keys <= references.get(full, frozenset()):
        return (full,)
    sentences = tuple(normalize_statement(part) for part in re.split(r"(?<=[.!?])\s+", claim.statement.strip()))
    if len(sentences) < 2:
        return ()
    matches = [keys & references.get(sentence, frozenset()) for sentence in sentences]
    return sentences if all(matches) and keys == set().union(*matches) else ()


def check_citations(claims: Iterable[ResearchClaim | Viewpoint], evidence: Mapping[UUID, Evidence],
                    references: Mapping[str, Set[UUID]]) -> Citations:
    support = {normalize_statement(statement): keys for statement, keys in references.items()}
    valid = checked = accepted = rejected = 0
    for claim in claims:
        keys = set(claim.evidence_ids)
        checked += len(keys)
        valid += sum(key in evidence for key in keys)
        if supported_parts(claim, evidence, support):
            accepted += 1
        else:
            rejected += 1
    return Citations(valid, checked, accepted, rejected)
