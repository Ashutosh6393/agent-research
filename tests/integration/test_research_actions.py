import json
from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from agent_research.agent.nodes.quality import ClaimReviews, EvidenceReview
from agent_research.agent.nodes.reporting import ReportDraft
from agent_research.agent.state import RunLimits
from agent_research.config import Settings
from agent_research.main import create_app
from agent_research.reliability.effects import ReplayStore
from agent_research.reliability.journal import ExecutionJournal, RecoverableInterruption
from agent_research.research.schemas import ModelUsage, ResearchPlan, ResearchRequest, SearchResult, Source
from agent_research.tools.search.tavily import SearchFailure
from agent_research.workers.postgres import PostgresResearchWorker
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]

NOW = datetime(2026, 1, 5, tzinfo=timezone.utc)
QUESTION = "Compare the monthly total for our team on the Basic plan with the budget."
PAGE = "https://prices.example/basic"
SEARCH = {"tool": "search", "subquestion_id": "price", "query": "Basic plan price"}
READ = {"tool": "read_page", "subquestion_id": "price", "url": PAGE}
DOCUMENT = {"tool": "read_document", "subquestion_id": "seats", "document_id": "team-seats"}
MULTIPLY = {"tool": "calculate", "subquestion_id": "total", "operation": "multiply", "operands": ["12", "5"],
            "unit": "euros"}
ASSESS = {"tool": "assess"}
ALL = [SEARCH, READ, DOCUMENT, MULTIPLY, ASSESS]


class FixedModel:
    """Return the next listed action and rate every excerpt as a direct answer."""

    def __init__(self, actions, *, repeat=None):
        self.actions, self.repeat = list(actions), repeat
        self.tasks: list[dict] = []
        self.schemas: list[str] = []

    def generate_structured(self, task, schema):
        payload = json.loads(task)
        self.schemas.append(schema.__name__)
        if schema is ResearchPlan:
            data = {"objective": "Compare the cost", "sub_questions": [
                {"id": "total", "question": "What is the monthly total?", "priority": "low"},
                {"id": "seats", "question": "How many seats does the team need?", "priority": "normal"},
                {"id": "price", "question": "What does the Basic plan cost per seat?", "priority": "high"},
            ], "search_queries": [{"query": "Basic plan price", "subquestion_id": "price"}]}
        elif schema is EvidenceReview:
            data = {"assessments": [
                {"evidence_id": row["evidence_id"], "subquestion_id": key, "relevance": "direct",
                 "credibility": "firsthand", "origin": payload["sources"][row["source_id"]]["title"]}
                for row in payload["evidence"] for key in row["associated_subquestion_ids"]]}
        elif schema is ReportDraft:
            data = {"findings": [{"statement": row["content"], "evidence_ids": [row["evidence_id"]], "confidence": 0.9}
                                 for row in payload["evidence"]]}
        elif schema is ClaimReviews:
            data = {"reviews": [{"index": claim["index"], "verdict": "supported",
                                 "citation_choices": [row["choice"] for row in claim["citation_options"]]}
                                for claim in payload["claims"]]}
        else:
            self.tasks.append(payload)
            data = self.actions.pop(0) if self.actions else self.repeat
            assert data is not None, "The app asked for more actions than this case expects"
        return data, ModelUsage(provider="openai", model="fixed", attempt=1, cost_usd=Decimal("0.01"))


class FixedSearch:
    def __init__(self, *, fails=False):
        self.calls, self.fails = [], fails

    def search(self, query):
        self.calls.append(query)
        if self.fails:
            raise SearchFailure("search_provider_failed")
        return [SearchResult(title="Basic plan", url=PAGE, snippet="Prices", provider="fixture", retrieved_at=NOW)]


class FixedPages:
    def __init__(self):
        self.calls = []

    def extract(self, result):
        self.calls.append(str(result.url))
        return Source(canonical_url=result.url, title=result.title, retrieval_timestamp=NOW,
                      extraction_status="success", content_hash="fixture-page",
                      extracted_content="The Basic plan costs 5 euros per seat each month.")


def documents_for(owner, *, reads=None):
    from agent_research.tools.documents import InternalDocument, LocalDocuments

    class CountedDocuments(LocalDocuments):
        def read_document(self, owner_id, document_id):
            if reads is not None:
                reads.append(document_id)
            return super().read_document(owner_id, document_id)

    return CountedDocuments([
        InternalDocument(document_id="team-seats", title="Team seats", version="3", updated_at=NOW,
                         allowed_owner_ids=[owner], text="The field team needs 12 seats."),
        InternalDocument(document_id="salary-review", title="Private salary review", version="1", updated_at=NOW,
                         allowed_owner_ids=[uuid4()], text="Private salary text."),
    ])


class Run:
    def __init__(self, owned_store, actions, *, reads=None, repeat=None, documents=None, search=None, reviewed=True,
                 enabled: bool | None = True, budget="0.50"):
        self.engine, self.store, self.owner, _ = owned_store
        self.model, self.search, self.pages = FixedModel(actions, repeat=repeat), search or FixedSearch(), FixedPages()
        self.reads = [] if reads is None else reads
        self.documents = documents or documents_for(self.owner, reads=self.reads)
        self.reviewed, self.enabled = reviewed, enabled
        self.job = ExecutionJournal(self.store).submit(
            self.owner, str(uuid4()), ResearchRequest(query=QUESTION, max_budget_usd=budget))

    def work(self, **changes):
        options = {"search": self.search, "extractor": self.pages, "model": self.model,
                   "quality_review": self.model if self.reviewed else None, "documents": self.documents,
                   "research_actions": self.enabled} | changes
        assert PostgresResearchWorker(self.store, **options).run_once()
        return self.store.get_job(self.owner, self.job).status

    def expire(self):
        with self.engine.begin() as connection:
            connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))

    def view(self):
        app = create_app(settings=Settings(_env_file=None), research_store=self.store,  # type: ignore[unexpected-keyword]
                         authenticate={"owner": self.owner}.get, documents=self.documents)
        with TestClient(app) as api:
            reply = api.get(f"/api/v1/research/{self.job}/report", headers={"Authorization": "Bearer owner"})
        assert reply.status_code == 200
        return reply.json()

    def links(self):
        return {item.content: item.associated_subquestion_ids
                for item in self.store.list_evidence(self.owner, self.job)}

    def outcomes(self):
        """The model sees what happened to each earlier proposal."""
        return [row["outcome"] for row in self.model.tasks[-1]["actions_so_far"]]


@pytest.mark.parametrize("reviewed", [True, False])
def test_comparison_links_web_document_and_calculation_to_their_questions(owned_store, reviewed):
    run = Run(owned_store, ALL, reviewed=reviewed)
    assert run.work() == "completed"
    assert run.links() == {
        "The Basic plan costs 5 euros per seat each month.": ["price"],
        "The field team needs 12 seats.": ["seats"],
        "12 × 5 = 60 euros": ["total"],
    }
    view = run.view()
    assert len(view["citations"]) == 3
    sources = {row["title"]: row for row in view["sources"]}
    assert "details" not in sources["Basic plan"]
    assert sources["Team seats"]["canonical_url"] == "document://local/team-seats/3"
    assert sources["Team seats"]["details"] == {"kind": "document", "document_id": "team-seats", "version": "3",
                                                "access": "listed_owners"}
    assert sources["Calculation: 12 × 5"]["details"] == {
        "kind": "calculation", "operation": "multiply", "inputs": ["12", "5"], "unit": "euros", "output": "60"}
    assert [row["id"] for row in run.model.tasks[0]["subquestions"]] == ["price", "seats", "total"]


def test_private_and_unknown_documents_look_the_same_and_are_never_read(owned_store):
    run = Run(owned_store, [SEARCH, READ, DOCUMENT | {"document_id": "salary-review"},
                            DOCUMENT | {"document_id": "no-such-document"}, ASSESS, ASSESS])
    assert run.work() == "partial"
    assert run.reads == []
    assert run.outcomes()[2:4] == ["document_not_available", "document_not_available"]
    # The model can repeat the ID it guessed, but never sees private titles or text.
    assert "Private salary" not in json.dumps(run.model.tasks)
    assert "salary-review" not in json.dumps(run.model.tasks[0])
    assert "Private salary" not in json.dumps(run.view())


@pytest.mark.parametrize("blocked,outcome", [
    ({"tool": "run_python", "subquestion_id": "total", "query": "print(12 * 5)"}, "tool_not_allowed"),
    (READ | {"url": "https://prices.example/never-found"}, "page_not_in_search"),
    (READ | {"url": "http://127.0.0.1/admin"}, "blocked_destination"),
    (MULTIPLY | {"operands": ["12", "7"]}, "calculation_input_unknown"),
    (MULTIPLY | {"operation": "power"}, "invalid_action"),
    (SEARCH | {"subquestion_id": "other", "query": "something else"}, "invalid_action"),
    ({"tool": "search", "subquestion_id": "price"}, "invalid_action"),
])
def test_blocked_proposals_make_no_call_and_use_a_turn(owned_store, blocked, outcome):
    run = Run(owned_store, [SEARCH, READ, blocked, DOCUMENT, ASSESS, ASSESS])
    assert run.work() == "partial"
    assert run.outcomes()[2] == outcome
    assert (run.search.calls, run.pages.calls, run.reads) == (["Basic plan price"], [PAGE], ["team-seats"])
    assert len(run.links()) == 2


def test_repeated_actions_stop_at_the_turn_limit(owned_store):
    run = Run(owned_store, [], repeat=SEARCH, reviewed=False)
    # A small hold per call leaves the turn limit as the first limit reached.
    from agent_research.reliability.effects import RunEffects
    from agent_research.research.services.run import run_research

    journal = ExecutionJournal(run.store)
    claim = journal.claim(run.owner, run.job)
    result = run_research(run.owner, run.job, store=run.store, model=run.model, search=run.search,
                          extractor=run.pages, documents=run.documents, managed=RunEffects(journal, claim),
                          limits=RunLimits(estimated_call_cost=Decimal("0.01")), research_actions=True)
    assert result.outcome == "partial" and "action_limit" in result.issues
    assert len(run.model.tasks) == 8
    assert run.search.calls == ["Basic plan price"]
    assert run.outcomes() == ["done", *["repeated_action"] * 6]


def test_tool_failure_keeps_earlier_evidence_and_records_the_gap(owned_store):
    run = Run(owned_store, [DOCUMENT, SEARCH, ASSESS, ASSESS], search=FixedSearch(fails=True))
    assert run.work() == "partial"
    assert run.links() == {"The field team needs 12 seats.": ["seats"]}
    assert run.outcomes()[1] == "search_provider_failed"
    report = run.view()["report"]["data"]
    assert [row["statement"] for row in report["key_findings"]] == ["The field team needs 12 seats."]
    assert any("Basic plan cost" in note for note in report["limitations"])


def test_missing_answer_after_review_returns_to_actions(owned_store):
    run = Run(owned_store, [SEARCH, READ, ASSESS, DOCUMENT, ASSESS])
    assert run.work() == "partial"
    assert run.model.tasks[3]["still_missing"] == ["seats", "total"]
    assert run.model.schemas.count("EvidenceReview") == 2
    assert len(run.links()) == 2


def test_asking_for_another_review_with_nothing_new_ends_the_loop(owned_store):
    run = Run(owned_store, [DOCUMENT, ASSESS, ASSESS])
    assert run.work() == "partial"
    assert run.model.schemas.count("ActionProposal") == 3
    assert run.model.schemas.count("EvidenceReview") == 1


def test_restart_between_turns_repeats_no_call(owned_store):
    run = Run(owned_store, ALL)
    first = PostgresResearchWorker(run.store, search=run.search, extractor=run.pages, model=run.model,
                                   quality_review=run.model, documents=run.documents, research_actions=True,
                                   interrupt_before=["assess"])
    assert first.run_once() and run.store.get_job(run.owner, run.job).status == "running"
    before = {item.evidence_id for item in run.store.list_evidence(run.owner, run.job)}
    run.expire()
    # The saved job keeps its workflow even when the switch is now off.
    assert run.work(research_actions=False) == "completed"
    assert {item.evidence_id for item in run.store.list_evidence(run.owner, run.job)} == before and len(before) == 3
    assert run.model.schemas.count("ActionProposal") == 5
    assert (run.search.calls, run.pages.calls, run.reads) == (["Basic plan price"], [PAGE], ["team-seats"])


def stop_once_after_saving_evidence(monkeypatch, *, number):
    save, seen = ReplayStore.save_evidence, []

    def interrupted(self, *args):
        save(self, *args)
        seen.append(1)
        if len(seen) == number:
            raise RecoverableInterruption()

    monkeypatch.setattr(ReplayStore, "save_evidence", interrupted)


@pytest.mark.parametrize("number", [1, 2, 3])
def test_restart_inside_a_turn_keeps_the_saved_evidence(owned_store, monkeypatch, number):
    stop_once_after_saving_evidence(monkeypatch, number=number)
    run = Run(owned_store, ALL)
    assert run.work() == "running"
    run.expire()
    assert run.work() == "completed"
    assert len(run.links()) == 3 and len(run.view()["citations"]) == 3
    assert run.model.schemas.count("ActionProposal") == 5
    assert (run.search.calls, run.pages.calls, run.reads) == (["Basic plan price"], [PAGE], ["team-seats"])


def test_restart_after_saving_evidence_also_works_without_actions(owned_store, monkeypatch):
    stop_once_after_saving_evidence(monkeypatch, number=1)
    run = Run(owned_store, [], enabled=False, reviewed=False)
    assert run.work() == "running"
    run.expire()
    assert run.work() == "partial"
    assert len(run.view()["citations"]) == 1


def test_access_removed_before_a_restart_blocks_the_read(owned_store, monkeypatch):
    stop_once_after_saving_evidence(monkeypatch, number=1)
    run = Run(owned_store, [SEARCH, READ, DOCUMENT, ASSESS, ASSESS])
    assert run.work() == "running"
    run.expire()
    reads = []
    assert run.work(documents=documents_for(uuid4(), reads=reads)) == "partial"
    assert reads == run.reads == []
    assert list(run.links().values()) == [["price"]]


def test_actions_are_off_by_default_and_need_the_setting(owned_store):
    assert Settings(_env_file=None).research_actions_enabled is False  # type: ignore[unexpected-keyword]
    run = Run(owned_store, [], enabled=None, reviewed=False)
    assert run.work() == "partial"
    assert "ActionProposal" not in run.model.schemas
    run.store.settings = Settings(_env_file=None, research_actions_enabled=True)  # type: ignore[unexpected-keyword]
    run = Run(owned_store, ALL, enabled=None)
    assert run.work() == "completed"


def test_running_job_keeps_the_earlier_workflow_when_the_switch_turns_on(owned_store):
    run = Run(owned_store, [], enabled=False, reviewed=False)
    first = PostgresResearchWorker(run.store, search=run.search, extractor=run.pages, model=run.model,
                                   interrupt_before=["extract"])
    assert first.run_once()
    run.expire()
    assert run.work(research_actions=True) == "partial"
    assert "ActionProposal" not in run.model.schemas and run.pages.calls == [PAGE]


def test_small_budget_keeps_money_for_the_final_checks(owned_store):
    # Plan and two choices fit. The review, draft, and final check stay reserved.
    run = Run(owned_store, [SEARCH, READ], budget="0.30")
    assert run.work() == "partial"
    assert run.model.schemas == ["ResearchPlan", "ActionProposal", "ActionProposal", "EvidenceReview",
                                 "ReportDraft", "ClaimReviews"]
    assert len(run.view()["report"]["data"]["key_findings"]) == 1


def test_logs_keep_inputs_and_document_text_out(owned_store, caplog):
    with caplog.at_level("INFO"):
        assert Run(owned_store, ALL).work() == "completed"
    assert "research_action execution=" in caplog.text and "tool=read_document outcome=done" in caplog.text
    for private in ("team-seats", "field team", "Basic plan price", "12 ×"):
        assert private not in caplog.text
