"""A slow web must not use up the time needed to write the report."""

import json
from datetime import datetime, timezone

from agent_research.llm.openai import OpenAIModelProvider
from agent_research.agent.nodes.quality import EvidenceReview
from agent_research.research.schemas import SearchResult, Source
from agent_research.research.services.run import run_research
from scripts.run_research_offline import FixedQualityModel
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]

NOW = datetime(2025, 5, 4, tzinfo=timezone.utc)


class SlowWorld:
    """Move a pretend clock forward for each call."""

    def __init__(self, *, pages, page_seconds, model_seconds=10):
        self.now, self.pages, self.page_seconds, self.model_seconds = 0.0, pages, page_seconds, model_seconds
        self.searches, self.reads = [], 0
        self.fixed = FixedQualityModel("rail-follow-up")

    def invoke_structured(self, task, schema):
        self.now += self.model_seconds
        return self.fixed.invoke_structured(task, schema)

    def search(self, query):
        self.searches.append(query)
        self.now += 5
        return [SearchResult.model_validate({
            "title": f"Notice {number}", "url": f"https://rail.example/{len(self.searches)}-{number}", "snippet": "",
            "provider": "fixture", "retrieved_at": NOW}) for number in range(self.pages)]

    def extract(self, result):
        self.reads += 1
        self.now += self.page_seconds
        return Source(canonical_url=result.url, title=result.title, retrieval_timestamp=NOW,
                      extraction_status="success", extracted_content=f"Service stopped on May {self.reads}.",
                      content_hash=f"page-{self.reads}")

    def run(self, store, owner, job, **options):
        model = OpenAIModelProvider(client=self)
        return run_research(owner, job, store=store, model=model, search=self, extractor=self, quality_review=model,
                            clock=lambda: self.now, **options)


def test_slow_pages_leave_time_for_a_report(owned_store):
    _, store, owner, job = owned_store
    world = SlowWorld(pages=15, page_seconds=12)
    result = world.run(store, owner, job)
    assert result.outcome == "partial" and "time_limit" in result.issues
    assert result.report is not None and result.report.data.key_findings
    assert 0 < world.reads < 15 and world.now < 180


def test_slow_first_round_is_not_followed_by_another(owned_store):
    _, store, owner, job = owned_store
    world = SlowWorld(pages=1, page_seconds=60)
    result = world.run(store, owner, job)
    assert result.outcome == "partial" and "time_limit" in result.issues
    assert result.report is not None and len(world.searches) == 1


def test_fast_runs_still_look_again(owned_store):
    _, store, owner, job = owned_store
    world = SlowWorld(pages=1, page_seconds=1, model_seconds=2)
    result = world.run(store, owner, job)
    assert result.report is not None and len(world.searches) > 1 and "time_limit" not in result.issues


class SlowActions(SlowWorld):
    """Keep choosing new searches and pages until something stops it."""

    turns = 0

    def invoke_structured(self, task, schema):
        if schema.__name__ != "ActionProposal":
            return super().invoke_structured(task, schema)
        self.now += self.model_seconds
        self.turns += 1
        _, usage = self.fixed.invoke_structured('{"evidence": [], "sources": {}}', EvidenceReview)
        if self.turns == 1:
            return {"tool": "search", "subquestion_id": "q1", "query": "rail service notice"}, usage
        return {"tool": "read_page", "subquestion_id": "q1", "url": f"https://rail.example/1-{self.turns - 2}"}, usage


def test_slow_actions_leave_time_for_a_report(owned_store):
    _, store, owner, job = owned_store
    world = SlowActions(pages=15, page_seconds=15)
    result = world.run(store, owner, job, research_actions=True)
    assert result.outcome == "partial" and "time_limit" in result.issues
    assert result.report is not None and world.now < 180


class LongPages(SlowWorld):
    """Give every page more text than its two excerpts can hold."""

    offered = 0

    def extract(self, result):
        source = super().extract(result)
        return source.model_copy(update={"extracted_content": f"{source.extracted_content} " + "More detail here. " * 100})

    def invoke_structured(self, task, schema):
        if schema.__name__ == "ReportDraft":
            self.offered = len({row["source_id"] for row in json.loads(task)["evidence"]})
        return super().invoke_structured(task, schema)


def test_later_rounds_keep_their_page_text(owned_store):
    _, store, owner, job = owned_store
    world = LongPages(pages=15, page_seconds=0, model_seconds=1)
    world.run(store, owner, job)
    assert len(world.searches) > 1 and world.reads == 30
    assert world.offered == 30
