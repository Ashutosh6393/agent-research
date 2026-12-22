from uuid import uuid4

import pytest

from agent_research.research.schemas import Evidence, ResearchClaim


def test_valid_rail_date_citation_does_not_support_a_cause():
    from agent_research.evaluation.quality import check_citations

    excerpt = Evidence(source_id=uuid4(), content="Service stopped on May 3.", associated_subquestion_ids=["date"])
    evidence = {excerpt.evidence_id: excerpt}
    references = {"Service stopped on May 3.": {excerpt.evidence_id}}
    cause = ResearchClaim(statement="An electrical fault caused the closure.",
                          evidence_ids=[excerpt.evidence_id], confidence=0.8)
    date = ResearchClaim(statement="Service stopped on May 3.", evidence_ids=[excerpt.evidence_id], confidence=0.8)

    rejected = check_citations([cause], evidence, references)
    assert (rejected.valid_references, rejected.supported_claims, rejected.unsupported_claims) == (1, 0, 1)
    accepted = check_citations([date], evidence, references)
    assert (accepted.valid_references, accepted.supported_claims, accepted.unsupported_claims) == (1, 1, 0)


def test_dataset_has_fifty_unique_cases_and_valid_source_references():
    from agent_research.evaluation.dataset import EvaluationDataset, load_dataset
    from pydantic import ValidationError

    dataset = load_dataset()
    assert len(dataset.select("full")) == 50
    assert len(dataset.select("fast")) == 10
    assert len({case.id for case in dataset.cases}) == 50
    raw = dataset.model_dump(mode="json")
    case = raw["cases"][0]
    with pytest.raises(ValidationError, match="unique"):
        EvaluationDataset.model_validate({**raw, "cases": [case, case]})
    case["findings"][0]["references"] = ["unknown"]
    with pytest.raises(ValidationError, match="reference"):
        EvaluationDataset.model_validate(raw)


def test_deepeval_adapter_uses_fixed_judge_and_preserves_unavailable_result():
    from agent_research.evaluation.deepeval import DeepEvalAdapter

    calls = []

    def judge(metric, question, answer, context):
        calls.append((metric, question, answer, context))
        return 0.75

    candidate = DeepEvalAdapter(judge=judge).measure("faithfulness", "When?", "May 3.", ("May 3.",))
    assert candidate.status == "measured" and candidate.score == 0.75
    assert len(calls) == 1
    missing = DeepEvalAdapter().measure("faithfulness", "When?", "May 3.", ())
    assert missing.status == "unavailable" and missing.score is None


def test_expected_gap_and_conflict_count_as_covered():
    from agent_research.evaluation.dataset import load_dataset
    from agent_research.evaluation.runner import evaluate_report, fixture_report

    by_id = {case.id: case for case in load_dataset().cases}
    for key in ["rail-gap", "rail-conflict"]:
        case = by_id[key]
        report, evidence, sources = fixture_report(case)
        results = evaluate_report(case, report, evidence, sources)
        assert results["research_coverage"].score == 1
        damaged = report.model_copy(update={"limitations": [], "disagreements": []})
        assert evaluate_report(case, damaged, evidence, sources)["research_coverage"].score < 1


def test_baseline_detects_removed_rail_citation(tmp_path):
    from agent_research.evaluation.baseline import compare
    from agent_research.evaluation.dataset import load_dataset
    from agent_research.evaluation.runner import run_fixture_suite

    dataset = load_dataset()
    baseline = run_fixture_suite(dataset, "fast")
    assert compare(baseline, run_fixture_suite(dataset, "fast")).passed
    baseline_bytes = baseline.model_dump_json()
    result = compare(baseline, run_fixture_suite(dataset, "fast", regression_case="rail-gap"))
    assert not result.passed and any(item.case_id == "rail-gap" for item in result.changes)
    assert baseline.model_dump_json() == baseline_bytes
    with pytest.raises(ValueError, match="incompatible"):
        compare(baseline, baseline.model_copy(update={"dataset_version": "other"}))


def test_candidate_report_is_actually_scored_and_missing_cases_are_reported():
    from agent_research.evaluation.baseline import compare
    from agent_research.evaluation.dataset import load_dataset
    from agent_research.evaluation.runner import CandidateReport, fixture_report, run_fixture_suite

    dataset = load_dataset()
    baseline = run_fixture_suite(dataset, "fast")
    case = next(item for item in dataset.cases if item.id == "rail-gap")
    report, evidence, sources = fixture_report(case)
    report.key_findings[0] = report.key_findings[0].model_copy(
        update={"statement": "An electrical fault caused the closure."},
    )
    candidate = run_fixture_suite(dataset, "fast", candidates={
        "rail-gap": CandidateReport(report=report, evidence=evidence, sources=sources),
    })
    by_case = {item.case_id: item.metrics for item in candidate.cases}
    assert by_case["rail-gap"]["citation_integrity"].score == 1
    assert by_case["rail-gap"]["citation_support"].score == 0
    assert by_case["rail-conflict"]["citation_support"].status == "unavailable"
    assert not compare(baseline, candidate).passed


def test_component_checks_catch_missing_queries_and_wrong_page_text():
    from datetime import datetime, timezone

    from agent_research.evaluation.dataset import load_dataset
    from agent_research.evaluation.runner import evaluate_components
    from agent_research.research.schemas import ResearchPlan, SearchResult, Source

    case = next(item for item in load_dataset().cases if item.id == "rail-gap")
    plan = ResearchPlan.model_validate({
        "objective": "Check rail notices", "sub_questions": [{"id": "answer", "question": "When did it stop?"}],
        "search_queries": [],
    })
    ref = case.sources[0]
    now = datetime(2025, 5, 4, tzinfo=timezone.utc)
    hits = [SearchResult(url=ref.url, title=ref.title, provider="fixture", snippet="", retrieved_at=now)]
    pages = [Source(canonical_url=ref.url, title=ref.title, extracted_content="Another subject entirely.",
                    content_hash="fixture", retrieval_timestamp=now, extraction_status="success")]
    scores = evaluate_components(case, plan=plan, search_results=hits, pages=pages)
    assert scores["planner_query_coverage"].score == 0
    assert scores["search_reference_recall"].score == 1
    assert scores["retrieval_passage_recall"].score == 0
