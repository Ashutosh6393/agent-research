from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

import pytest
from pydantic import ValidationError


def test_research_request_rejects_blank_query():
    from agent_research.research.schemas import ResearchRequest

    with pytest.raises(ValidationError) as error:
        ResearchRequest(query=" \t\n ")

    assert error.value.errors()[0]["loc"] == ("query",)


def test_research_request_limits_and_decimal_budget():
    from agent_research.research.schemas import ResearchRequest

    request = ResearchRequest(query="  Rail service  ", max_budget_usd="0.12345")
    assert request.query == "Rail service"
    assert request.max_budget_usd == Decimal("0.12345")
    for field, value in [("query", "x" * 5001), ("max_iterations", 4),
                         ("max_iterations", True), ("max_budget_usd", "0.51")]:
        with pytest.raises(ValidationError) as error:
            ResearchRequest.model_validate({"query": "rail", field: value})
        assert error.value.errors()[0]["loc"] == (field,)

    with pytest.raises(ValidationError) as error:
        ResearchRequest.model_validate(
            {"query": "long", "max_iterations": 1, "max_budget_usd": "0.10"},
            context={"max_query_length": 3},
        )
    assert error.value.errors()[0]["loc"] == ("query",)


def test_plan_only_accepts_queries_for_unique_subquestions():
    from agent_research.research.schemas import ResearchPlan

    item = {"id": "q1", "question": "When did service begin?"}
    data = {"objective": "Check the rail opening", "sub_questions": [item],
            "search_queries": [{"subquestion_id": "q1", "query": "rail opening date"}]}
    assert ResearchPlan.model_validate(data).search_queries[0].subquestion_id == "q1"
    for changes in [{"sub_questions": [item, item]},
                    {"search_queries": [{"subquestion_id": "q2", "query": "opening"}]},
                    {"search_queries": [{"subquestion_id": "q1", "query": " "}]}]:
        with pytest.raises(ValidationError):
            ResearchPlan.model_validate(data | changes)


def test_request_defaults_cannot_bypass_deployment_caps():
    from agent_research.research.schemas import ResearchRequest

    with pytest.raises(ValidationError) as error:
        ResearchRequest.model_validate(
            {"query": "rail"}, context={"max_iterations": 2, "max_budget_usd": Decimal("0.25")},
        )
    assert {item["loc"] for item in error.value.errors()} == {("max_iterations",), ("max_budget_usd",)}


def test_evidence_and_source_rules():
    from agent_research.research.schemas import Evidence, ResearchClaim, SearchResult, Source

    now = datetime.now(timezone.utc)
    data = {"canonical_url": "https://example.org/rail", "title": "Rail notice",
            "retrieval_timestamp": now}
    source = Source.model_validate(data | {"extraction_status": "failed"})
    assert source.domain == "example.org"
    with pytest.raises(ValidationError):
        Source.model_validate(data | {"extraction_status": "success"})
    with pytest.raises(ValidationError):
        SearchResult(title="Notice", url="file:///notice", snippet="", provider="fixture", retrieved_at=now)
    with pytest.raises(ValidationError):
        Evidence(source_id=source.source_id, content="Notice", associated_subquestion_ids=["q1"],
                 relevance_score=1.1)
    with pytest.raises(ValidationError):
        ResearchClaim(statement="Service opened", evidence_ids=[], confidence=0.5)


def test_execution_metadata_keeps_unknown_usage_and_checks_time():
    from agent_research.research.schemas import ExecutionMetadata

    data = {"execution_id": uuid4(), "started_at": "2025-01-01T01:00:00+01:00",
            "execution_status": "running"}
    metadata = ExecutionMetadata.model_validate(data)
    assert metadata.started_at.hour == 0
    assert metadata.total_tokens is metadata.estimated_cost is metadata.completed_at is None
    for changes in [{"retry_count": -1}, {"started_at": "2025-01-01T01:00:00"},
                    {"completed_at": "2025-01-01T02:00:00Z"}]:
        with pytest.raises(ValidationError):
            ExecutionMetadata.model_validate(data | changes)
