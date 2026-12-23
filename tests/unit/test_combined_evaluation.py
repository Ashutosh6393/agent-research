from agent_research.evaluation.dataset import EvaluationCase
from agent_research.evaluation.runner import evaluate_report, fixture_report


def test_combined_finding_requires_a_reviewed_quote_for_every_sentence():
    case = EvaluationCase.model_validate({
        "id": "two-claims", "family": "comparison", "question": "When did the two events happen?",
        "sources": [
            {"id": "north", "url": "https://north.example/notice", "title": "North notice",
             "origin": "North", "passage": "The north station opened on May 2."},
            {"id": "south", "url": "https://south.example/notice", "title": "South notice",
             "origin": "South", "passage": "The south station opened on May 3."},
        ],
        "findings": [
            {"id": "north-date", "topic": "north", "statement": "The north station opened on May 2.",
             "references": ["north"]},
            {"id": "south-date", "topic": "south", "statement": "The south station opened on May 3.",
             "references": ["south"]},
        ],
    })
    report, evidence, sources = fixture_report(case)
    north, south = report.key_findings
    combined = north.model_copy(update={"statement": f"{north.statement} {south.statement}",
                                       "evidence_ids": [*north.evidence_ids, *south.evidence_ids]})
    report.key_findings = [combined]
    scores = evaluate_report(case, report, evidence, sources)
    assert scores["research_completeness"].passed_items == 2
    assert scores["citation_support"].passed_items == 1

    combined.statement = f"{north.statement} The south station opened on May 5."
    assert evaluate_report(case, report, evidence, sources)["citation_support"].passed_items == 0

    combined.statement = f"{north.statement} {south.statement}"
    combined.evidence_ids = north.evidence_ids
    assert evaluate_report(case, report, evidence, sources)["citation_support"].passed_items == 0
