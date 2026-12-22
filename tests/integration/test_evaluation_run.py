from decimal import Decimal
from uuid import uuid4

import pytest

from agent_research.reliability.journal import ExecutionJournal
from agent_research.research.repositories import JobNotFound
from agent_research.research.schemas import ResearchRequest
from agent_research.research.services.store import ResearchStore
from test_pipeline_run import local_providers, owned_store as owned_store  # type: ignore[missing-import]


def test_owned_report_evaluation_saves_versions_and_exact_cost(owned_store):
    from agent_research.evaluation.dataset import load_dataset
    from agent_research.evaluation.storage import EvaluationStore
    from agent_research.workers.postgres import PostgresResearchWorker

    _, store, owner, _ = owned_store
    journal = ExecutionJournal(store)
    job = journal.submit(owner, "evaluation", ResearchRequest(query="When did rail service stop?"))
    model, search, extractor = local_providers()
    assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
    dataset = load_dataset()
    saved = EvaluationStore(store.sessions).evaluate_saved_report(
        owner, job, 1, dataset, "rail-gap", prompt_version="rail-prompt-v1",
    )
    reader = EvaluationStore(ResearchStore(store.sessions).sessions)
    result = reader.get(owner, saved.id)
    assert result == saved
    assert result.report_version == 1 and result.report_id == store.read_report(owner, job, 1).id
    assert result.execution_id == store.get_job(owner, job).execution.execution_id
    assert result.dataset_version == "research-v1"
    assert result.prompt_version == "rail-prompt-v1" and result.cost_usd == Decimal("0.02")
    assert result.cases[0].metrics["citation_integrity"].score == 1
    assert result.cases[0].metrics["citation_support"].score == 1
    with pytest.raises(JobNotFound):
        reader.get(uuid4(), saved.id)


def test_fixture_scores_are_saved_separately_from_owned_reports(owned_store):
    from agent_research.evaluation.dataset import load_dataset
    from agent_research.evaluation.runner import run_fixture_suite
    from agent_research.evaluation.storage import EvaluationStore

    _, store, owner, _ = owned_store
    suite = run_fixture_suite(load_dataset(), "fast")
    run = EvaluationStore(store.sessions).save_fixture_suite(suite)
    fresh = EvaluationStore(store.sessions)
    saved = fresh.get_fixture_suite(run.id)
    assert saved.profile == "fast" and saved.owner_id is None and saved.report_id is None
    assert {case.case_id: case.metrics for case in saved.cases} == {case.case_id: case.metrics for case in suite.cases}
    with pytest.raises(JobNotFound):
        fresh.get(owner, run.id)
