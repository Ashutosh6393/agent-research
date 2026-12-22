from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from .dataset import load_dataset
from .runner import evaluate_report, fixture_report

Defect = Literal["broken_citation", "unsupported_claim", "missing_finding"]


@dataclass(frozen=True)
class SeedResult:
    case_id: str
    defect: Defect
    clean_passed: bool
    detected: bool


def check_seeded_regressions() -> list[SeedResult]:
    known_cases = {case.id: case for case in load_dataset().cases}
    groups: dict[Defect, tuple[str, ...]] = {
        "broken_citation": ("csv-quoting", "backup-rotation", "cache-age", "queue-order"),
        "unsupported_claim": ("log-rotation", "image-export", "clock-sync", "read-replica"),
        "missing_finding": ("bus-fare", "museum-day", "permit-window", "ferry-stop"),
    }
    results = []
    for defect, ids in groups.items():
        for case_id in ids:
            case = known_cases[case_id]
            report, evidence, sources = fixture_report(case)
            clean = evaluate_report(case, report, evidence, sources)
            mutated = report.model_copy(deep=True)
            first = mutated.key_findings[0]
            if defect == "broken_citation":
                mutated.key_findings[0] = first.model_copy(update={"evidence_ids": [UUID(int=0)]})
                metric = "citation_integrity"
            elif defect == "unsupported_claim":
                mutated.key_findings[0] = first.model_copy(update={"statement": "The source was written in 1801."})
                metric = "citation_support"
            else:
                mutated.key_findings.pop(0)
                metric = "research_completeness"
            defective = evaluate_report(case, mutated, evidence, sources)
            score = defective[metric].score
            results.append(SeedResult(case_id, defect, clean[metric].score == 1, score is not None and score < 1))
    return results
