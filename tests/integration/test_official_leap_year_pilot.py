import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr, ValidationError

from agent_research.agent.nodes.quality import ClaimReviews, EvidenceReview, FollowUp
from agent_research.agent.nodes.reporting import ReportDraft
from agent_research.config import Settings
from agent_research.evaluation.dataset import DEFAULT_DATASET, load_dataset
from agent_research.llm.cloudflare import FINAL_REVIEW_MODEL, create_cloudflare_router
from agent_research.llm.openai import create_openai_provider
from agent_research.llm.router import ModelRoute, ModelRouter
from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.research.schemas import ModelUsage, ResearchPlan, SearchResult, Source
from agent_research.tools.search.tavily import create_tavily_provider
from scripts import run_benchmark_pilot
from test_leap_year_review_recovery import FACTS, OFFICIAL_URL, official_text  # type: ignore[missing-import]
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]


@pytest.mark.parametrize(("review_fails", "draft_fails", "use_numbered", "no_retry", "null_conflicts", "wire_review"), [
    (False, False, False, False, False, ""), (True, False, False, False, False, ""),
    (True, True, False, False, False, ""), (True, False, True, False, False, ""),
    (True, False, True, True, False, ""), (False, False, True, True, True, ""),
    pytest.param(False, False, True, True, True, "legacy", id="final-review-format"),
    pytest.param(False, False, True, True, True, "choices", id="claim-citation-choices"),
    pytest.param(False, False, True, True, True, "calendar", id="calendar-citation-recovery"),
    pytest.param(False, False, True, True, True, "strong-review", id="dedicated-final-review"),
    pytest.param(False, False, True, True, True, "normalized-prose", id="stable-calendar-facts"),
    pytest.param(False, False, True, True, True, "full-rule", id="full-calendar-rule"),
])
def test_source_directed_pilot_keeps_the_official_citation_for_both_years(
    owned_store, tmp_path, monkeypatch, review_fails, draft_fails, use_numbered, no_retry, null_conflicts, wire_review,
):
    requested_hosts = []
    calls: list[type[BaseModel]] = []
    dispatched = []
    authority = "aa.usno.navy.mil"
    extra_url = "https://aa.usno.navy.mil/faq/time"
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    dataset_name = "creator-topics-v3.json" if draft_fails else "creator-topics-v1.json"
    if use_numbered:
        dataset_name = "creator-topics-v4.json"
    calendar_case = wire_review == "calendar"
    normalize_prose = wire_review == "normalized-prose"
    full_rule = wire_review == "full-rule"
    strong_review = wire_review in {"strong-review", "normalized-prose", "full-rule"}
    primary_model_id = "openai/gpt-4o-mini" if strong_review else "calendar"
    use_calendar = calendar_case or strong_review
    official_url = "https://aa.usno.navy.mil/faq/calendars" if use_calendar else OFFICIAL_URL
    if full_rule:
        if path := os.environ.get("AGENT_RESEARCH_FULL_CALENDAR_TEXT"):
            official_excerpt = Path(path).read_text(encoding="utf-8")
        else:
            official_excerpt = "General calendar context. " * 30 + (
                "The Gregorian leap year rule is: Every year that is exactly divisible by four is a leap year, "
                "except for years that are exactly divisible by 100, but these centurial years are leap years "
                "if they are exactly divisible by 400. For example, the years 1700, 1800, and 1900 are not "
                "leap years, but the year 2000 is."
            )
    elif use_calendar:
        official_excerpt = ("A century year is a leap year only if it is exactly divisible by 400. "
                            "For example, the years 1700, 1800, and 1900 are not leap years, but the year 2000 is.")
        if path := os.environ.get("AGENT_RESEARCH_SAVED_CALENDAR_REPORT"):
            saved = json.loads(Path(path).read_text(encoding="utf-8"))["candidate"]
            source_id = next(s["source_id"] for s in saved["sources"] if s["canonical_url"] == official_url)
            official_excerpt = next(e["content"] for e in saved["evidence"] if e["source_id"] == source_id
                                    and "1900" in e["content"] and "2000" in e["content"])
    else:
        official_excerpt = official_text()
    if not use_calendar and (draft_fails or use_numbered) and not os.environ.get("AGENT_RESEARCH_SAVED_LEAP_REPORT"):
        dataset = load_dataset(DEFAULT_DATASET.with_name("creator-topics-v3.json"))
        case = next(case for case in dataset.cases if case.id == "gregorian-leap-years")
        official_excerpt = " ".join(row.aliases[-1] for row in case.findings)

    def search(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        hosts = body.get("include_domains", [])
        requested_hosts.append(hosts)
        urls = [official_url, extra_url] if hosts == [authority] else ["https://calendar.example/blog"]
        return httpx.Response(200, json={"results": [{"url": url} for url in urls]})

    class Reader:
        def extract(self, result: SearchResult) -> Source:
            url = str(result.url)
            return Source(canonical_url=result.url, title=url,
                          extracted_content=official_excerpt if url == official_url else "A page about timekeeping.",
                          content_hash=url, extraction_status="success", retrieval_timestamp=now)

    class CutOffReview:
        def with_structured_output(self, schema, **options):
            return self

        def invoke(self, task):
            return {"raw": SimpleNamespace(response_metadata={"finish_reason": "length"}), "parsed": None,
                    "parsing_error": ValueError("private provider payload")}

    adapter = create_openai_provider(model_id="fixture", api_key=SecretStr("fixture"),
                                     model_factory=lambda **_: CutOffReview())

    class FinalReviewReply:
        def __init__(self, args: dict):
            self.args = args

        def with_structured_output(self, schema, **options):
            self.parser = PydanticToolsParser(tools=[schema], first_tool_only=True)
            return self

        def invoke(self, task):
            raw = AIMessage(content="", tool_calls=[{"id": "final", "name": "ClaimReviews", "args": self.args}])
            try:
                return {"raw": raw, "parsed": self.parser.invoke(raw), "parsing_error": None}
            except ValidationError as error:
                return {"raw": raw, "parsed": None, "parsing_error": error}

    class Model:
        def __init__(self, model_id: str = primary_model_id):
            self.model_id = model_id

        def generate_structured[Reply: BaseModel](self, task: str, schema: type[Reply]) -> tuple[Reply, ModelUsage]:
            calls.append(schema)
            dispatched.append((schema, self.model_id))
            payload = json.loads(task)
            reply: dict[str, object]
            if schema is ResearchPlan:
                reply = {"objective": "Explain both years", "sub_questions": [
                    {"id": year, "question": f"Was {year} a Gregorian leap year?"} for year in FACTS
                ], "search_queries": [
                    {"subquestion_id": year, "query": f"Gregorian leap year {year}"} for year in FACTS
                ]}
            elif schema is EvidenceReview:
                if wire_review and calls.count(EvidenceReview) == 1:
                    return schema.model_validate({"assessments": []}), ModelUsage(
                        provider="fixture", model=self.model_id, attempt=1,
                    )
                if no_retry and not null_conflicts:
                    if calls.count(EvidenceReview) == 2:
                        return adapter.generate_structured(task, schema)
                    return schema.model_validate({"assessments": []}), ModelUsage(
                        provider="fixture", model="calendar", attempt=1,
                    )
                if review_fails:
                    raise ProviderFailure(FailureCode.INVALID_REPLY, operation="model", provider="fixture")
                reply = {"assessments": [
                    {"evidence_id": row["evidence_id"], "subquestion_id": year, "relevance": "direct",
                     "credibility": "firsthand", "origin": "U.S. Naval Observatory"}
                    for row in payload["evidence"]
                    if payload["sources"][row["source_id"]]["title"] == official_url
                    for year in row["associated_subquestion_ids"]
                ]}
                if null_conflicts:
                    reply["conflicts"] = None
            elif schema is FollowUp and (review_fails or wire_review):
                reply = {"queries": [{"query": f"Naval Observatory century year {year}", "subquestion_id": year}
                                     for year in FACTS]}
            elif schema is ClaimReviews:
                if calendar_case:
                    assert len(payload["claims"]) == 1
                    fixture = {"reviews": [{"index": 0, "verdict": "supported", "citation_choices": [999]}]}
                    final_adapter = create_openai_provider(model_id="fixture", api_key=SecretStr("fixture"),
                        model_factory=lambda **_: FinalReviewReply(fixture))
                    return final_adapter.generate_structured(task, schema)
                excerpts = {row["evidence_id"]: row["content"] for row in payload["evidence"]}
                if use_numbered:
                    numbered = {row["evidence_id"]: row["sentences"] for row in payload["evidence"]}
                    reviews = [
                        {"index": str(index) if wire_review else index, "verdict": "supported",
                         "answered_subquestion_ids": None if wire_review else [year], "citations": [
                            {"evidence_id": key, "sentence": str(number) if wire_review else number}
                            for key in finding["evidence_ids"]
                            for number, sentence in enumerate(numbered[key], start=1) if year in sentence
                        ]} for index, (year, finding) in enumerate(zip(FACTS, payload["claims"], strict=True))
                    ]
                    reply = {"reviews": reviews}
                    if wire_review == "choices" or strong_review:
                        for (year, finding), review in zip(zip(FACTS, payload["claims"], strict=True), reviews,
                                                          strict=True):
                            if "citation_options" in finding:
                                review.pop("citations")
                                review["citation_choices"] = [str(row["choice"]) for row in finding["citation_options"]
                                                              if year in row["text"]]
                            elif year == "1900":
                                review["citations"] = [{"evidence_id": "00000000-0000-0000-0000-000000000001",
                                                        "sentence": 1}]
                    if wire_review:
                        review_reply = {"reviews": [*reviews, {"index": "9"}]}
                        if strong_review:
                            def send(request: httpx.Request) -> httpx.Response:
                                body = json.loads(request.content)
                                assert body["model"] == FINAL_REVIEW_MODEL and body["reasoning_effort"] == "none"
                                assert body["max_completion_tokens"] == 1200
                                assert request.headers["cf-aig-max-attempts"] == "1"
                                return httpx.Response(200, json={
                                    "id": "local-review", "object": "chat.completion", "created": 1,
                                    "model": "gpt-5.4-mini-2026-03-17",
                                    "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                                        "role": "assistant", "content": None, "tool_calls": [{
                                            "id": "one", "type": "function", "function": {
                                                "name": "ClaimReviews", "arguments": json.dumps(review_reply),
                                            },
                                        }],
                                    }}],
                                })

                            with httpx.Client(transport=httpx.MockTransport(send), trust_env=False) as transport:
                                route = create_cloudflare_router(settings, model_factory=lambda **options: ChatOpenAI(
                                    http_client=transport, **options,
                                )).final_review
                                assert route is not None
                                result = route.client.generate_structured(task, schema)
                        else:
                            final_adapter = create_openai_provider(model_id=self.model_id, api_key=SecretStr("fixture"),
                                model_factory=lambda **_: FinalReviewReply(review_reply))
                            result = final_adapter.generate_structured(task, schema)
                        assert [row["index"] for row in payload["claims"]] == [0, 1]
                        return result
                elif draft_fails:
                    reply = {"reviews": [
                        {"index": index, "verdict": "supported", "answered_subquestion_ids": list(FACTS),
                         "citations": [{"evidence_id": key, "quote": finding["statement"]}
                                       for key in finding["evidence_ids"]]}
                        for index, finding in enumerate(payload["claims"])
                    ]}
                else:
                    reply = {"reviews": [
                        {"index": index, "verdict": "supported", "citations": [
                            {"evidence_id": key, "quote": excerpts[key]}
                            for key in finding["evidence_ids"] if year in excerpts[key]
                        ], **({"answered_subquestion_ids": list(FACTS)} if review_fails else {})}
                        for index, (year, finding) in enumerate(zip(FACTS, payload["claims"], strict=True))
                    ]}
            else:
                if draft_fails:
                    assert schema is ReportDraft
                    raise ProviderFailure(FailureCode.INVALID_REPLY, operation="model", provider="fixture")
                extra = next(row["evidence_id"] for row in payload["evidence"] if row["content"] == "A page about timekeeping.")
                coverage = payload["coverage"]
                if review_fails:
                    coverage = [
                        {"subquestion_id": year, "status": "covered", "evidence_ids": [
                            row["evidence_id"] for row in payload["evidence"]
                            if year in row["associated_subquestion_ids"] and year in row["content"]
                        ]} for year in FACTS
                    ]
                wording = {"1900": "February ended without an extra day in 1900.",
                           "2000": "The calendar included an extra February day in 2000."} if normalize_prose else FACTS
                reply = {"findings": [
                    {"statement": wording[row["subquestion_id"]], "evidence_ids": [*row["evidence_ids"][:1], extra],
                     "confidence": 0.9} for row in coverage if row["status"] == "covered"
                    and (not calendar_case or row["subquestion_id"] == "2000")
                ]}
            return schema.model_validate(reply), ModelUsage(provider="fixture", model=self.model_id, attempt=1)

    model = Model()
    settings = Settings(_env_file=None, cloudflare_api_token=SecretStr("fixture"), tavily_api_key=SecretStr("fixture"),
                        cloudflare_account_id="a" * 32, cloudflare_gateway_id="offline",
                        cloudflare_openai_model="openai/gpt-4o-mini", cloudflare_xai_model="xai/grok",
                        cloudflare_openai_max_call_usd=Decimal("0.05"), cloudflare_xai_max_call_usd=Decimal("0.05"),
                        cloudflare_final_review_model=FINAL_REVIEW_MODEL if strong_review else None,
                        cloudflare_final_review_max_call_usd=Decimal("0.05") if strong_review else None)
    review_route = None
    if strong_review:
        configured_review = create_cloudflare_router(settings, model_factory=lambda **_: None).final_review
        assert configured_review is not None
        review_route = replace(configured_review, client=Model(FINAL_REVIEW_MODEL))
    monkeypatch.setattr(run_benchmark_pilot, "Settings", lambda: settings)
    def stop_on_failure(event):
        if review_fails and not no_retry and event.kind == "failure":
            raise ProviderFailure(event.code, operation="model", provider=event.provider)

    monkeypatch.setattr(run_benchmark_pilot, "create_cloudflare_router",
                        lambda _: ModelRouter(primary=ModelRoute("fixture", model, lambda *_: Decimal("0.05")),
                                              on_event=stop_on_failure, final_review=review_route))
    monkeypatch.setattr(run_benchmark_pilot, "create_tavily_provider",
                        lambda **options: create_tavily_provider(**options, transport=httpx.MockTransport(search)))
    monkeypatch.setattr(run_benchmark_pilot, "PageExtractor", Reader)
    output = tmp_path / "official-leap-year.jsonl"
    run_benchmark_pilot.main([
        "--live", "--dataset", str(DEFAULT_DATASET.with_name(dataset_name)),
        "--case", "gregorian-leap-years", "--strategy", "targeted", "--source-domain", authority,
        "--model-cap", "0.30", "--search-cap", "0.02", "--output", str(output),
        *(["--no-retry"] if no_retry else []),
    ])

    result = json.loads(output.read_text(encoding="utf-8"))
    candidate = result["candidate"]
    sources = {row["source_id"]: row["canonical_url"] for row in candidate["sources"]}
    evidence = {row["evidence_id"]: row["source_id"] for row in candidate["evidence"]}
    findings = candidate["report"]["key_findings"]
    if full_rule:
        assert len(findings) == 3
        assert set(FACTS.values()) <= {row["statement"] for row in findings}
        score = result["scores"]["supporting_findings"]
        assert (score["passed_items"], score["checked_items"]) == (1, 1)
    elif calendar_case:
        assert {row["statement"] for row in findings} == {"1900 was not a leap year.", "2000 was a leap year."}
        assert "claim_review_invalid_choice" in result["issues"]
    elif draft_fails:
        assert len(findings) == 1
        assert {"1900", "2000"} <= set(findings[0]["statement"].replace(",", "").split())
        assert result["scores"]["research_completeness"]["passed_items"] == 2
        assert "synthesis_unavailable" not in result["issues"]
        assert calls.count(ReportDraft) == 1 and calls.count(ClaimReviews) == 1
    elif normalize_prose:
        assert {row["statement"] for row in findings} in (set(FACTS.values()),
                                                         {"1900 was not a leap year.", "2000 was a leap year."})
    else:
        assert {row["statement"] for row in findings} == set(FACTS.values())
    assert all({sources[evidence[key]] for key in row["evidence_ids"]} == {official_url} for row in findings)
    assert result["source_domain"] == authority
    assert requested_hosts and all(hosts == [authority] for hosts in requested_hosts)
    assert len(calls) * Decimal("0.05") + len(requested_hosts) * Decimal("0.02") <= Decimal(result["ceiling_usd"])
    assert result["ceiling_usd"] == "0.38"
    if use_numbered:
        assert result["scores"]["research_completeness"]["passed_items"] == 2
        assert result["scores"]["research_completeness"]["checked_items"] == 2
        assert "claim_review_quote_mismatch" not in result["issues"]
    if review_fails:
        assert calls.count(EvidenceReview) == 2
        assert result["outcome"] == "completed"
        assert result["execution"]["quality_counts"]["covered_questions"] == 2
    if no_retry:
        assert result["execution"]["retry_count"] == result["execution"]["fallback_count"] == 0
        failures = [row for row in result["model_events"] if row["kind"] == "failure"]
        if wire_review:
            assert calls == [ResearchPlan, EvidenceReview, FollowUp, EvidenceReview, ReportDraft, ClaimReviews]
            assert len(requested_hosts) == 4
            assert not failures
            assert result["outcome"] == ("partial" if calendar_case else "completed")
        elif null_conflicts:
            assert calls == [ResearchPlan, EvidenceReview, ReportDraft, ClaimReviews]
            assert not failures
            assert result["outcome"] == "completed"
        else:
            assert calls == [ResearchPlan, EvidenceReview, FollowUp, EvidenceReview, ReportDraft, ClaimReviews]
            assert len(requested_hosts) == 4
            assert [(row["step"], row["attempt"], row["reason"]) for row in failures] == [
                ("EvidenceReview", 4, "output_length"),
            ]
            assert sum(Decimal(row["reserved_usd"]) for row in result["model_events"]
                       if row["reserved_usd"] is not None) == Decimal("0.30")
        assert "private provider payload" not in output.read_text(encoding="utf-8")
    if strong_review:
        assert dispatched == [(schema, primary_model_id) for schema in calls[:-1]] + [(ClaimReviews, FINAL_REVIEW_MODEL)]
        assert "official calendar example" not in candidate["report"]["methodology"]
        assert result["scores"]["citation_support"]["passed_items"] == (3 if full_rule else 2)
    if normalize_prose:
        assert "Published the requested Gregorian year facts" in candidate["report"]["methodology"]
