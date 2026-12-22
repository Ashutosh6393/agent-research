from pydantic import Field

from agent_research.research.schemas.common import ResearchData

from .runner import EvaluationSuite


class Regression(ResearchData):
    case_id: str
    metric: str
    before: float | None
    after: float | None
    reason: str


class Comparison(ResearchData):
    passed: bool
    changes: list[Regression] = Field(default_factory=list)


def compare(baseline: EvaluationSuite, candidate: EvaluationSuite) -> Comparison:
    before = {case.case_id: case.metrics for case in baseline.cases}
    after = {case.case_id: case.metrics for case in candidate.cases}
    if ((baseline.dataset_version, baseline.evaluator_version, baseline.profile, baseline.judge_enabled) !=
            (candidate.dataset_version, candidate.evaluator_version, candidate.profile, candidate.judge_enabled)
            or before.keys() != after.keys()
            or len(before) != len(baseline.cases) or len(after) != len(candidate.cases)):
        raise ValueError("Evaluation runs use incompatible cases, versions or profiles")
    changes = []
    for case_id, metrics in before.items():
        for name, old in metrics.items():
            current = after[case_id].get(name)
            value = current.score if current is not None else None
            if old.score is not None and (value is None or value < old.score):
                changes.append(Regression(case_id=case_id, metric=name, before=old.score, after=value,
                                          reason="measurement_missing" if value is None else "score_dropped"))
    return Comparison(passed=not changes, changes=changes)
