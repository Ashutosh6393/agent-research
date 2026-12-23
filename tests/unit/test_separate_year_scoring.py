import pytest

from agent_research.evaluation.dataset import DEFAULT_DATASET, EvaluationCase, load_dataset
from agent_research.evaluation.runner import evaluate_report, fixture_report


def test_required_years_score_separately_and_context_cannot_replace_the_rule():
    case = EvaluationCase.model_validate({
        "id": "calendar", "family": "technical", "question": "What is the rule, and what happened in both years?",
        "sources": [
            {"id": "rule", "url": "https://calendar.example/rules", "title": "Rules", "origin": "Rules",
             "passage": "Century years need to divide by 400."},
            {"id": "years", "url": "https://calendar.example/years", "title": "Examples", "origin": "Examples",
             "passage": "1900 missed the leap day and 2000 had it."},
        ],
        "findings": [
            {"id": "rule", "topic": "rule", "statement": "Century years need to divide by 400.",
             "references": ["rule"], "supporting_references": ["years"], "required": False},
            {"id": "1900", "topic": "1900", "statement": "1900 missed the leap day.", "references": ["years"]},
            {"id": "2000", "topic": "2000", "statement": "2000 had the leap day.", "references": ["years"]},
        ],
    })
    report, evidence, sources = fixture_report(case)
    rule, missing, included = report.key_findings
    report.key_findings = [rule.model_copy(update={"evidence_ids": [*rule.evidence_ids, *included.evidence_ids]}),
                           included]
    scores = evaluate_report(case, report, evidence, sources)
    assert (scores["research_completeness"].passed_items, scores["research_completeness"].checked_items) == (1, 2)
    assert scores["supporting_findings"].passed_items == 1

    report.key_findings.append(missing)
    assert evaluate_report(case, report, evidence, sources)["research_completeness"].passed_items == 2

    report.key_findings[0] = rule.model_copy(update={"evidence_ids": included.evidence_ids})
    assert evaluate_report(case, report, evidence, sources)["supporting_findings"].passed_items == 0


@pytest.mark.parametrize(("statements", "score"), [
    (["1900 was not a leap year."], 1),
    (["2000 was a leap year."], 1),
    (["1900 was not a leap year, but 2000 was."], 2),
    (["1900 was a leap year.", "2000 was not a leap year."], 0),
    (["null"], 0),
    ([], 0),
])
def test_v4_checks_each_year_and_its_citation(statements, score):
    dataset = load_dataset(DEFAULT_DATASET.with_name("creator-topics-v4.json"))
    case = next(case for case in dataset.cases if case.id == "gregorian-leap-years")
    report, evidence, sources = fixture_report(case)
    rule, year, _ = report.key_findings
    report.key_findings = [year.model_copy(update={"statement": text}) for text in statements]

    result = evaluate_report(case, report, evidence, sources)
    assert result["research_completeness"].passed_items == score
    assert result["research_completeness"].checked_items == 2

    report.key_findings = [claim.model_copy(update={"evidence_ids": rule.evidence_ids})
                           for claim in report.key_findings]
    assert evaluate_report(case, report, evidence, sources)["research_completeness"].passed_items == 0


def test_v4_accepts_the_saved_combined_wording_only_with_support_for_both_sentences():
    dataset = load_dataset(DEFAULT_DATASET.with_name("creator-topics-v4.json"))
    case = next(case for case in dataset.cases if case.id == "gregorian-leap-years")
    report, evidence, sources = fixture_report(case)
    rule, year, _ = report.key_findings
    text = ("According to the Gregorian calendar, years evenly divisible by 4 are leap years, except for "
            "centurial years that are not evenly divisible by 400. "
            "Therefore, 1900 is not a leap year while 2000 is a leap year.")
    combined = year.model_copy(update={"statement": text, "evidence_ids": [*rule.evidence_ids, *year.evidence_ids]})
    report.key_findings = [combined]
    result = evaluate_report(case, report, evidence, sources)
    assert (result["research_completeness"].passed_items, result["research_completeness"].checked_items) == (2, 2)
    assert result["citation_support"].passed_items == 1
    assert result["supporting_findings"].passed_items == 1

    report.key_findings = [combined.model_copy(update={"evidence_ids": rule.evidence_ids})]
    assert evaluate_report(case, report, evidence, sources)["research_completeness"].passed_items == 0
    report.key_findings = [combined.model_copy(update={"statement": text.replace("1900 is not", "1900 is")})]
    assert evaluate_report(case, report, evidence, sources)["research_completeness"].passed_items == 0
