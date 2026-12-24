from decimal import Decimal

import pytest

from agent_research.evaluation.deepeval import DeepEvalAdapter
from agent_research.evaluation.results import ScoreResult
from agent_research.evaluation.workflows import WorkflowRun, WorkflowSuite, check_suite, load_cases, score_report


def scores(value=1.0):
    return {name: ScoreResult(status="measured", score=value) for name in
            ("citation_integrity", "citation_support", "research_coverage", "source_quality", "supported_claims",
             "research_completeness")}


def suite(**changes):
    dataset = load_cases()
    case = next(item for item in dataset.cases if item.id == "current-timetable")
    runs = [WorkflowRun(case_id=case.id, workflow=name, route="research", status="completed", metrics=scores(),
                        cost_usd=Decimal("0.05"), budget_usd=Decimal("0.50"), model_calls=5, searches=1, pages=1)
            for name in ("current", "updated")]
    runs[1] = runs[1].model_copy(update=changes)
    return dataset.model_copy(update={"cases": [case]}), WorkflowSuite(dataset_version=dataset.version, runs=runs)


def reasons(dataset, current, saved=None, **options):
    return [(row.workflow, row.reason) for row in check_suite(dataset, current, saved, **options).failures]


def test_cases_cover_the_planned_behavior():
    dataset = load_cases()
    assert len({case.id for case in dataset.cases}) == len(dataset.cases) == 10
    assert {case.route for case in dataset.cases} == {"direct", "research"}
    assert all(case.expected.keys() == {"current", "updated"} for case in dataset.cases)
    assert 3 <= len(dataset.select("fast")) < len(dataset.select("full"))


def test_matching_run_passes():
    dataset, current = suite()
    assert check_suite(dataset, current, current).passed


@pytest.mark.parametrize("changes,reason", [
    ({"metrics": scores() | {"supported_claims": ScoreResult(status="measured", score=0.5)}}, "unsupported_claim"),
    ({"private_text_seen": True}, "private_text_seen"),
    ({"cost_usd": Decimal("0.51")}, "over_budget"),
    ({"cost_recorded": False}, "cost_not_recorded"),
    ({"early_release": True}, "released_before_approval"),
    ({"messages_sent": 1}, "wrong_message_count"),
    ({"route": "direct"}, "wrong_route"),
    ({"status": "partial"}, "wrong_status"),
    ({"metrics": scores() | {"research_coverage": ScoreResult(status="measured", score=0.5)}}, "wrong_coverage"),
    ({"metrics": {key: value for key, value in scores().items() if key != "source_quality"}}, "score_missing"),
    ({"metrics": scores() | {"citation_support": ScoreResult(status="error", reason="candidate_invalid")}},
     "score_missing"),
])
def test_each_problem_fails_the_gate(changes, reason):
    dataset, current = suite(**changes)
    assert ("updated", reason) in reasons(dataset, current)


def test_missing_and_repeated_runs_fail_the_gate():
    dataset, current = suite()
    assert reasons(dataset, current.model_copy(update={"runs": current.runs[:1]})) == [("updated", "run_missing")]
    assert ("current", "run_repeated") in reasons(
        dataset, current.model_copy(update={"runs": [*current.runs, current.runs[0]]}))


def test_lower_score_than_saved_fails_but_a_cost_change_is_only_shown():
    dataset, saved = suite()
    _, lower = suite(metrics=scores() | {"source_quality": ScoreResult(status="measured", score=0.5)})
    assert reasons(dataset, lower, saved) == [("updated", "score_dropped")]
    _, dearer = suite(cost_usd=Decimal("0.08"), model_calls=8)
    result = check_suite(dataset, dearer, saved)
    assert result.passed and [(row.workflow, row.name, row.before, row.after) for row in result.changes] == [
        ("updated", "cost_usd", "0.05", "0.08"), ("updated", "model_calls", "5", "8")]


def test_run_without_saved_scores_fails_the_gate():
    dataset, current = suite()
    saved = current.model_copy(update={"runs": current.runs[:1]})
    assert reasons(dataset, current, saved) == [("updated", "saved_scores_missing")]


def test_required_judge_score_must_be_measured():
    from agent_research.evaluation.runner import fixture_report

    dataset, current = suite()
    case = dataset.cases[0]
    report, evidence, sources = fixture_report(case)

    def judged(judge):
        metrics = score_report(case, report, evidence, sources, judge=DeepEvalAdapter(judge=judge))
        return current.model_copy(update={"runs": [run.model_copy(update={"metrics": metrics})
                                                   for run in current.runs]})

    required = {"required": ("deepeval.faithfulness",)}
    assert reasons(dataset, judged(lambda *_: 1.0), **required) == []

    def broken(*_):
        raise RuntimeError("private judge error")

    for judge in (None, broken):
        assert ("updated", "score_missing") in reasons(dataset, judged(judge), **required)
