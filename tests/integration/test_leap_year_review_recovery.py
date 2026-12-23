import json
import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from agent_research.agent.nodes.quality import ClaimReviews, EvidenceReview, FollowUp
from agent_research.agent.state import RunLimits
from agent_research.evaluation.pilot import pilot_ceiling
from agent_research.llm.router import ModelRoute, ModelRouter
from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.research.schemas import ModelUsage, ResearchPlan, ResearchRequest, SearchResult, Source
from agent_research.research.services.run import run_research
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]


OFFICIAL_URL = "https://aa.usno.navy.mil/faq/leap_years"
FACTS = {
    "1900": "1900 was not a leap year because it is not divisible by 400.",
    "2000": "2000 was a leap year because it is divisible by 400.",
}


def official_text() -> str:
    path = os.environ.get("AGENT_RESEARCH_SAVED_LEAP_REPORT")
    if not path:
        return "Century years must be divisible by 400. 1900 was not a leap year, but 2000 was."
    candidate = json.loads(Path(path).read_text(encoding="utf-8"))["candidate"]
    source_id = next(source["source_id"] for source in candidate["sources"] if source["canonical_url"] == OFFICIAL_URL)
    return "\n".join(row["content"] for row in candidate["evidence"] if row["source_id"] == source_id)


@pytest.mark.parametrize("failed_review_calls", [0, 2])
def test_saved_official_evidence_survives_review_failure_under_the_pilot_cap(owned_store, failed_review_calls):
    _, store, owner, _ = owned_store
    model_cap, search_cap = Decimal("0.30"), Decimal("0.02")
    request = ResearchRequest(query="Why was 1900 not a leap year while 2000 was?", max_iterations=2,
                              max_budget_usd=model_cap)
    job = store.create_job(owner, request)
    searches, calls, reviewed_years = [], [], []
    review_count = 0
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)

    class Search:
        def search(self, query: str) -> list[SearchResult]:
            searches.append(query)
            urls = [OFFICIAL_URL] if query == "Gregorian calendar rule" else []
            if len(searches) <= 2:
                urls.extend(f"https://calendar.example/source-{number}" for number in range(3))
            return [SearchResult(url=url, title="Calendar", snippet="", provider="fixture", retrieved_at=now)
                    for url in urls]

    class Reader:
        def extract(self, result: SearchResult) -> Source:
            url = str(result.url)
            body = official_text() if url == OFFICIAL_URL else f"A general calendar guide at {url}."
            return Source(canonical_url=result.url, title=result.title, extracted_content=body, content_hash=url,
                          extraction_status="success", retrieval_timestamp=now)

    class Model:
        def generate_structured(self, task, schema):
            nonlocal review_count
            calls.append(schema)
            payload = json.loads(task)
            if schema is ResearchPlan:
                reply = {"objective": "Check both years", "sub_questions": [
                    {"id": "rule", "question": "What is the century-year rule?"},
                    {"id": "1900", "question": "Why was 1900 not a leap year?"},
                    {"id": "2000", "question": "Why was 2000 a leap year?"},
                ], "search_queries": [
                    {"subquestion_id": "rule", "query": "Gregorian calendar rule"},
                    {"subquestion_id": "1900", "query": "1900 leap year"},
                    {"subquestion_id": "2000", "query": "2000 leap year"},
                ]}
            elif schema is EvidenceReview:
                review_count += 1
                if review_count <= failed_review_calls:
                    raise ProviderFailure(FailureCode.INVALID_REPLY, operation="model", provider="fixture")
                assert sum("rule" in row["associated_subquestion_ids"] for row in payload["evidence"]) <= 2
                reviews = [
                    {"evidence_id": row["evidence_id"], "subquestion_id": key, "relevance": "direct",
                     "credibility": "firsthand", "origin": "U.S. Naval Observatory"}
                    for row in payload["evidence"]
                    if payload["sources"][row["source_id"]]["domain"] == "aa.usno.navy.mil"
                    for key in row["associated_subquestion_ids"]
                ]
                reviewed_years.append({row["subquestion_id"] for row in reviews})
                reply = {"assessments": reviews}
            elif schema is FollowUp:
                pytest.fail("The same saved evidence or the local follow-up query should suffice")
            elif schema is ClaimReviews:
                cited = {key for claim in payload["claims"] for key in claim["evidence_ids"]}
                assert {row["evidence_id"] for row in payload["evidence"]} == cited
                excerpts = {row["evidence_id"]: row["content"] for row in payload["evidence"]}
                reply = {"reviews": [
                    {"index": index, "verdict": "supported", "citations": [
                        {"evidence_id": key, "quote": excerpts[key]} for key in claim["evidence_ids"]
                    ]} for index, claim in enumerate(payload["claims"])
                ]}
            else:
                reply = {"findings": [
                    {"statement": FACTS[row["subquestion_id"]], "evidence_ids": row["evidence_ids"][:1],
                     "confidence": 0.9}
                    for row in payload["coverage"] if row["status"] == "covered" and row["subquestion_id"] in FACTS
                ]}
            return schema.model_validate(reply), ModelUsage(provider="fixture", model="calendar", attempt=1)

    model = Model()
    router = ModelRouter(primary=ModelRoute("fixture", model, lambda *_: Decimal("0.05")))
    result = run_research(owner, job.id, store=store, router=router, search=Search(), extractor=Reader(),
                          quality_review=model, search_strategy="targeted", limits=RunLimits(searches=4))

    assert reviewed_years and reviewed_years[-1] >= {"1900", "2000"}
    assert result.report is not None and "follow_up_budget_limit" not in result.issues
    assert {claim.statement for claim in result.report.data.key_findings} == set(FACTS.values())
    sources = {source.source_id: str(source.canonical_url) for source in store.list_sources(owner, job.id)}
    assert {sources[key] for key in result.report.data.sources} == {OFFICIAL_URL}
    if failed_review_calls:
        assert len(searches) == 4
        assert {year for year in FACTS if any(year in query for query in searches[2:])} == set(FACTS)
    else:
        assert len(searches) == 2
    assert len(calls) * Decimal("0.05") <= model_cap
    assert len(calls) * Decimal("0.05") + len(searches) * search_cap <= pilot_ceiling(
        1, model_cap, search_cap, 4, strategies=("targeted",),
    ) == Decimal("0.38")
