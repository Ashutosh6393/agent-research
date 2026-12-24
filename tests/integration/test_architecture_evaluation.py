"""Run the fixed cases through both real workflows and hold them to their agreed results."""

import pytest

from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]

CASES = ("everyday-explanation", "current-timetable", "unclear-battery", "internal-seats", "monthly-total",
         "rail-conflict", "wrong-depot-hour", "unknown-cause", "approved-send", "private-document")


def compare(owned_store, case_id, **options):
    from agent_research.evaluation.workflows import WorkflowSuite, check_suite, load_cases, load_scores
    from scripts.compare_workflows_offline import run_case

    _, store, owner, _ = owned_store
    dataset = load_cases()
    case = next(item for item in dataset.cases if item.id == case_id)
    runs = {name: run_case(store, owner, case, name, **options) for name in ("current", "updated")}
    result = check_suite(dataset.model_copy(update={"cases": [case]}),
                         WorkflowSuite(dataset_version=dataset.version, runs=list(runs.values())), load_scores())
    return runs, result


@pytest.mark.parametrize("case_id", CASES)
def test_both_workflows_give_the_agreed_result(owned_store, case_id):
    runs, result = compare(owned_store, case_id)
    assert result.failures == [] and result.changes == []
    coverage = {name: run.metrics["research_coverage"].score for name, run in runs.items()}
    assert coverage["updated"] >= coverage["current"]
    assert all(run.elapsed_ms > 0 for run in runs.values())


@pytest.mark.parametrize("case_id", ["current-timetable", "rail-conflict"])
def test_broken_citation_is_caught_in_both_workflows(owned_store, case_id):
    _, result = compare(owned_store, case_id, break_citation=True)
    assert {(row.workflow, row.reason) for row in result.failures} >= {
        ("current", "unsupported_claim"), ("updated", "unsupported_claim")}
    assert {row.case_id for row in result.failures} == {case_id}


def test_direct_answer_creates_no_job(owned_store):
    runs, _ = compare(owned_store, "everyday-explanation")
    assert (runs["updated"].route, runs["updated"].model_calls, runs["updated"].searches) == ("direct", 1, 0)
    assert runs["current"].route == "research" and runs["current"].model_calls > 1


def test_leaked_private_text_is_noticed(owned_store, monkeypatch):
    from agent_research.tools.documents import LocalDocuments

    # Break the access rule, so the check itself is tested.
    monkeypatch.setattr("agent_research.tools.documents.authorize_document", lambda *_: None)
    monkeypatch.setattr("agent_research.agent.nodes.actions.authorize_document", lambda *_: None, raising=False)
    monkeypatch.setattr(LocalDocuments, "list_documents",
                        lambda self, _owner: [row for row in self._documents.values()])
    _, result = compare(owned_store, "private-document")
    assert ("updated", "private_text_seen") in {(row.workflow, row.reason) for row in result.failures}
