import json
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from agent_research.agent.nodes.quality import ClaimReviews, EvidenceReview
from agent_research.agent.state import RunLimits
from agent_research.research.schemas import ModelUsage, ResearchPlan, ResearchRequest, SearchResult, Source
from agent_research.research.services.run import run_research
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]


@pytest.mark.parametrize("has_explanation", [True, False])
def test_miri_temperature_alone_does_not_answer_why(owned_store, has_explanation):
    _, store, owner, _ = owned_store
    question = "Why must Webb's MIRI instrument be colder than the other instruments?"
    reason = (
        "MIRI detects longer infrared wavelengths than Webb's other instruments. "
        "Its detectors need to be colder to suppress electrical noise that can hide faint signals."
    )
    url = "https://science.nasa.gov/mission/webb/cryocooler/"
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    job = store.create_job(owner, ResearchRequest(query=question, max_iterations=1))

    class Model:
        def generate_structured(self, task, schema):
            payload = json.loads(task)
            if schema is ResearchPlan:
                reply = {
                    "objective": "Explain the instrument's cooling needs",
                    "sub_questions": [{"id": "cause", "question": question}],
                    "search_queries": [{"query": "Webb MIRI cooler detector noise", "subquestion_id": "cause"}],
                }
            elif schema is EvidenceReview:
                reply = {"assessments": [
                    {"evidence_id": row["evidence_id"], "subquestion_id": "cause",
                     "relevance": "direct" if reason in row["content"] else "background",
                     "credibility": "firsthand", "origin": "NASA"}
                    for row in payload["evidence"]
                ]}
            elif schema is ClaimReviews:
                reply = {"reviews": [
                    {"index": row["index"], "verdict": "supported",
                     "citation_choices": [item["choice"] for item in row["citation_options"]
                                          if item["text"] in row["statement"]]}
                    for row in payload["claims"]
                ]}
            else:
                reply = {"findings": [
                    {"statement": reason, "evidence_ids": [row["evidence_id"]], "confidence": 0.9}
                    for row in payload["evidence"]
                    if reason in row["content"] and payload.get("subquestions", {}).get("cause") == question
                ]}
            usage = ModelUsage(provider="fixture", model="fixed", attempt=1, cost_usd=Decimal("0.01"))
            return schema.model_validate(reply), usage

    class Search:
        def search(self, query):
            return [SearchResult(url=url, title="Cryocooler", snippet="", provider="fixture", retrieved_at=now)]

    class Extractor:
        def extract(self, result):
            introduction = "Webb's MIRI instrument operates at 7 kelvin. " + "Mission overview and timeline. " * 40
            passage = reason if has_explanation else "The cooler uses helium."
            return Source(canonical_url=result.url, title=result.title, extracted_content=introduction + passage,
                          content_hash="fixture", extraction_status="success", retrieval_timestamp=now)

    model = Model()
    result = run_research(owner, job.id, store=store, model=model, search=Search(), extractor=Extractor(),
                          quality_review=model, limits=RunLimits(searches=1, pages=1))
    assert result.report is not None
    execution = store.get_job(owner, job.id).execution
    assert execution is not None and execution.quality_counts is not None

    if has_explanation:
        assert result.outcome == "completed", result.issues
        assert execution.quality_counts.covered_questions == 1
        assert [claim.statement for claim in result.report.data.key_findings] == [reason]
        sources = store.list_sources(owner, job.id)
        assert len(sources) == 1 and str(sources[0].canonical_url) == url
        assert result.report.data.sources == [sources[0].source_id]
    else:
        assert result.outcome == "partial"
        assert "missing_coverage" in result.issues
        assert execution.quality_counts.covered_questions == 0
        assert result.report.data.key_findings == []
