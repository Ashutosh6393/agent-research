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
                    references: Mapping[str, Set[UUID]],
                    supporting: Mapping[str, Set[UUID]] | None = None) -> tuple[str, ...]:
    keys = set(claim.evidence_ids)
    if not keys or not keys <= evidence.keys():
        return ()

    def has_support(parts: tuple[str, ...]) -> bool:
        allowed: set[UUID] = set()
        for part in parts:
            primary = references.get(part, frozenset())
            if not keys & primary:
                return False
            allowed.update(primary)
            if supporting is not None:
                allowed.update(supporting.get(part, ()))
        return keys <= allowed

    full = normalize_statement(claim.statement)
    if has_support((full,)):
        return (full,)
    sentences = tuple(normalize_statement(part) for part in re.split(r"(?<=[.!?])\s+", claim.statement.strip()))
    return sentences if len(sentences) >= 2 and has_support(sentences) else ()


def check_citations(claims: Iterable[ResearchClaim | Viewpoint], evidence: Mapping[UUID, Evidence],
                    references: Mapping[str, Set[UUID]],
                    supporting: Mapping[str, Set[UUID]] | None = None) -> Citations:
    support = {normalize_statement(statement): keys for statement, keys in references.items()}
    valid = checked = accepted = rejected = 0
    for claim in claims:
        keys = set(claim.evidence_ids)
        checked += len(keys)
        valid += sum(key in evidence for key in keys)
        if supported_parts(claim, evidence, support, supporting):
            accepted += 1
        else:
            rejected += 1
    return Citations(valid, checked, accepted, rejected)
