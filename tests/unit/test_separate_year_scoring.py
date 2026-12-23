from agent_research.evaluation.dataset import EvaluationCase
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
