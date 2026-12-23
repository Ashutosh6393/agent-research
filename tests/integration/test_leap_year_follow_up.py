import json
from datetime import datetime, timezone
from decimal import Decimal

from agent_research.agent.nodes.quality import ClaimReviews, EvidenceReview, FollowUp
from agent_research.agent.state import RunLimits
from agent_research.research.schemas import ModelUsage, ResearchPlan, ResearchRequest, SearchResult, Source
from agent_research.research.services.run import run_research
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]


def test_leap_year_run_uses_its_last_searches_for_both_missing_examples(owned_store):
    _, store, owner, _ = owned_store
    request = ResearchRequest(query="Why was 1900 not a leap year while 2000 was?", max_iterations=2)
    job = store.create_job(owner, request)
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rule = "Century years are leap years only when divisible by 400."
    facts = {"rule": rule, "1900": "1900 was not a leap year.", "2000": "2000 was a leap year."}
    searches = []
    pages_read = []
    missing_rounds = []

    class FixedModel:
        def generate_structured(self, task, schema):
            payload = json.loads(task)
            if schema is ResearchPlan:
                reply = {
                    "objective": "Explain and check both calendar examples",
                    "sub_questions": [{"id": key, "question": question} for key, question in (
                        ("rule", "What is the Gregorian leap-year rule for century years?"),
                        ("1900", "Why was 1900 not a leap year?"),
                        ("2000", "Why was 2000 a leap year?"),
                    )],
                    "search_queries": [
                        {"subquestion_id": "rule", "query": "Gregorian leap-year rule"},
                        {"subquestion_id": "rule", "query": "another calendar rule"},
                        {"subquestion_id": "1900", "query": "1900 leap year"},
                        {"subquestion_id": "2000", "query": "2000 leap year"},
                    ],
                }
            elif schema is EvidenceReview:
                reply = {"assessments": [
                    {"evidence_id": row["evidence_id"], "subquestion_id": key, "relevance": "direct",
                     "credibility": "firsthand", "origin": "U.S. Naval Observatory"}
                    for row in payload["evidence"] for key in row["associated_subquestion_ids"]
                    if facts[key] in row["content"]
                ]}
            elif schema is FollowUp:
                missing_rounds.append(set(payload["missing"]))
                reply = {"queries": [
                    {"subquestion_id": "1900", "query": "site:usno.navy.mil 1900 Gregorian calendar"},
                    {"subquestion_id": "1900", "query": "another 1900 calendar page"},
                    {"subquestion_id": "2000", "query": "site:usno.navy.mil 2000 Gregorian calendar"},
                ]}
            elif schema is ClaimReviews:
                evidence = {row["evidence_id"]: row["content"] for row in payload["evidence"]}
                reply = {"reviews": [
                    {"index": index, "verdict": "supported", "citations": [
                        {"evidence_id": key, "quote": evidence[key]} for key in claim["evidence_ids"]
                    ]} for index, claim in enumerate(payload["claims"])
                ]}
            else:
                reply = {"findings": [
                    {"statement": facts[key], "evidence_ids": [row["evidence_id"]], "confidence": 0.9}
                    for row in payload["evidence"] for key in row["associated_subquestion_ids"]
                    if facts[key] in row["content"]
                ]}
            usage = ModelUsage(provider="fixture", model="calendar", attempt=1, cost_usd=Decimal("0.01"))
            return schema.model_validate(reply), usage

    class FixedSearch:
        def search(self, query: str) -> list[SearchResult]:
            searches.append(query)
            year = next((key for key in ("1900", "2000") if key in query), None)
            if query == "Gregorian leap-year rule":
                urls = ["https://aa.usno.navy.mil/faq/leap_years"]
            elif year and query.startswith("site:usno.navy.mil"):
                urls = [f"https://calendar.example/notes/{year}", f"https://aa.usno.navy.mil/faq/{year}"]
            else:
                urls = ["https://calendar.example/overview"]
            return [SearchResult(url=url, title="Calendar", snippet="", provider="fixture", retrieved_at=now)
                    for url in urls]

    class FixedExtractor:
        def extract(self, result: SearchResult) -> Source:
            url = str(result.url)
            pages_read.append(url)
            assert result.url.path is not None
            key = result.url.path.rsplit("/", 1)[-1]
            if result.url.host == "aa.usno.navy.mil":
                body = rule if key == "leap_years" else ("A general introduction to calendars. " * 45 + facts[key])
            else:
                body = "Leap years add a day to February."
            return Source(canonical_url=result.url, title=result.title, extracted_content=body,
                          content_hash=url, extraction_status="success", retrieval_timestamp=now)

    model = FixedModel()
    result = run_research(owner, job.id, store=store, model=model, search=FixedSearch(), extractor=FixedExtractor(),
                          quality_review=model, search_strategy="targeted", limits=RunLimits(searches=4))

    assert searches[:2] and set(searches[:2]) == {"Gregorian leap-year rule", "1900 leap year"}
    assert set(searches[2:]) == {"site:usno.navy.mil 1900 Gregorian calendar", "site:usno.navy.mil 2000 Gregorian calendar"}
    assert missing_rounds == [{"1900", "2000"}]
    assert pages_read[2:4] == ["https://aa.usno.navy.mil/faq/1900", "https://aa.usno.navy.mil/faq/2000"]
    assert result.outcome == "completed", result.issues
    assert result.report is not None
    assert {claim.statement for claim in result.report.data.key_findings} == set(facts.values())
    sources = {row.source_id: row.canonical_url.host for row in store.list_sources(owner, job.id)}
    assert {sources[key] for key in result.report.data.sources} == {"aa.usno.navy.mil"}
