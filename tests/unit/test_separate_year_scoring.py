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


@pytest.mark.parametrize(("statements", "score"), [
    (["The year 1900 was not a leap year because it is a centurial year not divisible by 400.",
      "The year 2000 was a leap year because it meets the criteria as a centurial year that is divisible by 400."], 2),
    (["1900 was a common year, whereas 2000 included a leap day."], 2),
    (["2000 had a leap day and 1900 didn't have a leap day."], 2),
    (["The year 1900 wasn't a leap year."], 1),
    (["1900 was a leap year, whereas 2000 did not have a leap day."], 0),
    (["1900 was a common year, whereas 2000 was a common year."], 0),
    (["2000 had a leap day, but 1900 did not have a leap day because it is divisible by 400."], 0),
    (["The year 2000 was a leap year because it is not divisible by 400."], 0),
    (["1900 may not have had a leap day."], 0),
    (["1900 was a common year. The Moon is made of cheese."], 0),
    (["1900 was not only a leap year."], 0),
    (["1900 was a common year, but 1900 was a leap year."], 0),
    (["null"], 0),
])
def test_v4_scores_cited_year_facts_without_adding_answer_phrases(statements, score):
    dataset = load_dataset(DEFAULT_DATASET.with_name("creator-topics-v4.json"))
    case = next(case for case in dataset.cases if case.id == "gregorian-leap-years")
    report, evidence, sources = fixture_report(case)
    rule, year, _ = report.key_findings
    report.key_findings = [year.model_copy(update={"statement": text}) for text in statements]
    scores = evaluate_report(case, report, evidence, sources)
    assert scores["research_completeness"].passed_items == score
    assert scores["research_completeness"].checked_items == 2
    if score:
        assert scores["citation_support"].passed_items == len(statements)

    report.key_findings = [claim.model_copy(update={"evidence_ids": rule.evidence_ids})
                           for claim in report.key_findings]
    assert evaluate_report(case, report, evidence, sources)["research_completeness"].passed_items == 0


@pytest.mark.parametrize(("statement", "score"), [
    ("The Gregorian calendar determines leap years by the rule that years evenly divisible by 4 are leap years, "
     "with the exception of centurial years that are not evenly divisible by 400.", 1),
    ("In the Gregorian calendar, every year divisible by four is a leap year, except for century years "
     "not divisible by four hundred.", 1),
    ("Years divisible by 4 are leap years, except for century years that are divisible by 400.", 0),
    ("Years divisible by 4 are leap years, except for century years not divisible by 100.", 0),
    ("Every year divisible by 4 is a leap year.", 0),
])
def test_v4_checks_the_complete_calendar_rule_and_its_citation(statement, score):
    dataset = load_dataset(DEFAULT_DATASET.with_name("creator-topics-v4.json"))
    case = next(case for case in dataset.cases if case.id == "gregorian-leap-years")
    report, evidence, sources = fixture_report(case)
    rule, year, _ = report.key_findings
    paraphrase = rule.model_copy(update={"statement": statement})
    report.key_findings = [paraphrase]
    scores = evaluate_report(case, report, evidence, sources)
    assert scores["supporting_findings"].passed_items == score
    assert scores["research_completeness"].passed_items == 0
    report.key_findings = [paraphrase.model_copy(update={"evidence_ids": year.evidence_ids})]
    assert evaluate_report(case, report, evidence, sources)["supporting_findings"].passed_items == 0


@pytest.mark.parametrize(("statement", "score"), [
    ("The year 1900 was not a leap year because, although it was divisible by 4, it was also divisible by 100 "
     "and not by 400. The year 2000 was a leap year because, although it was divisible by 100, it was also "
     "divisible by 400.", 2),
    ("The year 1900 was not a leap year because, although it was not divisible by 4, it was also divisible by "
     "100 and not by 400. The year 2000 was a leap year because it was divisible by 400.", 0),
    ("The year 1900 was not a leap year because it is divisible by 100 but not by 400. "
     "In contrast, the year 2000 was a leap year as it meets the criterion of being divisible by 400.", 2),
    ("2000 was a leap year since it is evenly divisible by 400 and divisible by 100. "
     "Conversely, 1900 was a common year because it was divisible by 100 and not by 400.", 2),
    ("1900 was not a leap year because it is divisible by 100 but not by 400.", 1),
    ("1900 was not a leap year because it is not divisible by 100 or by 400. "
     "In contrast, 2000 was a leap year because it is divisible by 400.", 0),
    ("1900 was not a leap year because it is not divisible by 100 and not by 400. "
     "In contrast, 2000 was a leap year because it is divisible by 400.", 0),
    ("1900 was a leap year because it is divisible by 100. Conversely, 2000 was not a leap year.", 0),
    ("1900 was not a leap year because it is divisible by 100. In contrast, 2000 was a leap year.", 0),
    ("1900 was not a leap year. In contrast, 2000 was a leap year. Both years had 400 days.", 0),
])
def test_v4_validates_each_divisibility_check_in_a_cited_multi_sentence_answer(statement, score):
    dataset = load_dataset(DEFAULT_DATASET.with_name("creator-topics-v4.json"))
    case = next(case for case in dataset.cases if case.id == "gregorian-leap-years")
    report, evidence, sources = fixture_report(case)
    rule, year, _ = report.key_findings
    claim = year.model_copy(update={"statement": statement})
    report.key_findings = [claim]
    measures = evaluate_report(case, report, evidence, sources)
    assert measures["research_completeness"].passed_items == score
    assert measures["citation_support"].passed_items == int(bool(score))
    report.key_findings = [claim.model_copy(update={"evidence_ids": rule.evidence_ids})]
    assert evaluate_report(case, report, evidence, sources)["research_completeness"].passed_items == 0


@pytest.mark.parametrize(("exception", "rule_years"), [
    ("are leap years if they are also exactly divisible by 400", (1, 2)),
    ("are common years if they are also divisible by 400", (0, 0)),
    ("are leap years if they are also divisible by 100", (0, 0)),
])
def test_v4_checks_a_split_rule_and_its_year_examples(exception, rule_years):
    dataset = load_dataset(DEFAULT_DATASET.with_name("creator-topics-v4.json"))
    case = next(case for case in dataset.cases if case.id == "gregorian-leap-years")
    report, evidence, sources = fixture_report(case)
    rule, year, _ = report.key_findings
    text = ("The Gregorian calendar determines leap years as follows: a year is a leap year if it is divisible by 4, "
            f"except for years that are exactly divisible by 100. However, those centurial years {exception}. "
            "Therefore, the year 1900 was not a leap year, while the year 2000 was a leap year.")
    claim = year.model_copy(update={"statement": text, "evidence_ids": [*rule.evidence_ids, *year.evidence_ids]})
    report.key_findings = [claim]
    scores = evaluate_report(case, report, evidence, sources)
    assert (scores["supporting_findings"].passed_items, scores["research_completeness"].passed_items) == rule_years
    report.key_findings = [claim.model_copy(update={"evidence_ids": year.evidence_ids})]
    scores = evaluate_report(case, report, evidence, sources)
    assert scores["citation_support"].passed_items == 0
    assert scores["supporting_findings"].passed_items == 0
