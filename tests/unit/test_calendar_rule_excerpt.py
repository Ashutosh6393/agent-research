from datetime import datetime, timezone
from uuid import uuid4

from agent_research.agent.nodes.calendar import recover_calendar_claims
from agent_research.agent.nodes.retrieve import excerpt_starts
from agent_research.evaluation.dataset import DEFAULT_DATASET, load_dataset
from agent_research.evaluation.runner import evaluate_report, fixture_report
from agent_research.research.schemas import Evidence, Source


URL = "https://aa.usno.navy.mil/faq/calendars"
RULE = ("The Gregorian leap year rule is: Every year that is exactly divisible by four is a leap year, "
        "except for years that are exactly divisible by 100, but these centurial years are leap years "
        "if they are exactly divisible by 400.")
YEARS = "For example, the years 1700, 1800, and 1900 are not leap years, but the year 2000 is."


def test_year_excerpt_keeps_the_full_preceding_rule_inside_its_size_limit():
    text = "General calendar context. " * 30 + f"{RULE} {YEARS} Other details follow."
    excerpts = [text[start:start + 500] for start in excerpt_starts(text, {"1900", "2000"})]
    assert len(excerpts) <= 2
    assert any(RULE in part and YEARS in part for part in excerpts)


def test_long_preceding_sentence_does_not_push_the_year_out_of_the_excerpt():
    text = "A very long introduction " + "of many words " * 50 + f" {YEARS} End."
    excerpts = [text[start:start + 500] for start in excerpt_starts(text, {"1900", "2000"})]
    assert any(YEARS in part for part in excerpts)
    assert all(len(part) <= 500 for part in excerpts)


def test_full_calendar_passage_is_eligible_for_rule_credit_but_clipped_proof_is_not():
    dataset = load_dataset(DEFAULT_DATASET.with_name("creator-topics-v4.json"))
    case = next(item for item in dataset.cases if item.id == "gregorian-leap-years")
    report, evidence, sources = fixture_report(case)
    rule, year, _ = report.key_findings
    year_evidence = next(item for item in evidence if item.evidence_id == year.evidence_ids[0])
    report.key_findings = [rule.model_copy(update={"evidence_ids": [year_evidence.evidence_id]})]
    year_evidence.content = f"{RULE} {YEARS}"
    assert evaluate_report(case, report, evidence, sources)["supporting_findings"].passed_items == 1
    year_evidence.content = f"{RULE.split('except for', maxsplit=1)[1]} {YEARS}"
    assert evaluate_report(case, report, evidence, sources)["supporting_findings"].passed_items == 0


def test_source_checked_calendar_report_includes_a_complete_rule_when_requested():
    dataset = load_dataset(DEFAULT_DATASET.with_name("creator-topics-v4.json"))
    case = next(item for item in dataset.cases if item.id == "gregorian-leap-years")
    source = Source(source_id=uuid4(), canonical_url=URL, title="Introduction to Calendars",
                    retrieval_timestamp=datetime.now(timezone.utc), extraction_status="success",
                    extracted_content=f"{RULE} {YEARS}", content_hash="fixture")
    item = Evidence(source_id=source.source_id, content=f"{RULE} {YEARS}", associated_subquestion_ids=["years"])
    questions = {"years": "Why did 1900 and 2000 have different outcomes?"}
    report, _, _ = fixture_report(case)
    report.sources = [source.source_id]
    report.key_findings = recover_calendar_claims(case.question, questions, [item], {source.source_id: URL}, explain=True)
    scores = evaluate_report(case, report, [item], [source])
    assert scores["research_completeness"].passed_items == 2
    assert scores["supporting_findings"].passed_items == 1
