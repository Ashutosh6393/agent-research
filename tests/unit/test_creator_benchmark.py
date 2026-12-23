from agent_research.evaluation.dataset import DEFAULT_DATASET, load_dataset
from agent_research.evaluation.runner import evaluate_report, fixture_report, run_fixture_suite


DATASET = DEFAULT_DATASET.with_name("creator-topics-v1.json")


def test_creator_benchmark_has_ten_offline_cases_with_reviewed_findings():
    dataset = load_dataset(DATASET)
    assert len(dataset.cases) == 10
    assert len({case.question for case in dataset.cases}) == 10
    assert all(len(case.findings) == len({item.topic for item in case.findings}) == 2 for case in dataset.cases)
    assert all(len(case.sources) >= 2 for case in dataset.cases)
    assert all(source.url.scheme == "https" and not (source.url.host or "").endswith(".example")
               for case in dataset.cases for source in case.sources)
    suite = run_fixture_suite(dataset, "full")
    for case in suite.cases:
        completeness = case.metrics["research_completeness"]
        support = case.metrics["citation_support"]
        assert (completeness.passed_items, completeness.checked_items) == (2, 2)
        assert (support.passed_items, support.checked_items) == (2, 2)


def test_creator_benchmark_catches_a_missing_finding_and_an_incorrect_number():
    dataset = load_dataset(DATASET)
    case = next(item for item in dataset.cases if item.id == "earthquake-magnitude")
    report, evidence, sources = fixture_report(case)

    omitted = report.model_copy(update={"key_findings": report.key_findings[:1]})
    assert evaluate_report(case, omitted, evidence, sources)["research_completeness"].passed_items == 1

    wrong = report.model_copy(deep=True)
    wrong.key_findings[1].statement = "A magnitude 7 earthquake releases 10 times as much energy as a magnitude 6."
    scores = evaluate_report(case, wrong, evidence, sources)
    assert scores["research_completeness"].passed_items == 1
    assert scores["citation_support"].passed_items == 1
