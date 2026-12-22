from datetime import datetime, timezone
from threading import Barrier
from typing import cast
from uuid import uuid4

from agent_research.agent.nodes.retrieve import Retrieval
from agent_research.agent.state import ResearchState, RunLimits
from agent_research.research.interfaces import ContentExtractor
from agent_research.research.schemas import ResearchPlan, SearchResult
from agent_research.research.services.store import ResearchStore


def test_strategy_runs_independent_searches_in_parallel_and_broad_search_once():
    plan = ResearchPlan.model_validate({
        "objective": "Check the notice",
        "sub_questions": [{"id": "date", "question": "When?"}, {"id": "cause", "question": "Why?"}],
        "search_queries": [{"subquestion_id": "date", "query": "rail notice date"},
                           {"subquestion_id": "cause", "query": "rail notice cause"}],
    })
    state: ResearchState = {"format_version": 1, "job_id": str(uuid4()), "execution_id": str(uuid4()),
                            "plan": plan.model_dump(mode="json"), "plan_id": str(uuid4()), "issues": [],
                            "request": {"query": "When and why did service stop?"}}

    class Store:
        def record_search(self, *_args):
            pass

    class Search:
        def __init__(self, barrier=None):
            self.barrier = barrier
            self.queries = []

        def search(self, query):
            self.queries.append(query)
            if self.barrier is not None:
                self.barrier.wait(timeout=2)
            return [SearchResult(title="Rail notice", url="https://rail.example/notice",
                                 snippet="", provider="fixed", retrieved_at=datetime.now(timezone.utc))]

    parallel = Search(Barrier(2))
    retrieval = Retrieval(cast(ResearchStore, Store()), uuid4(), uuid4(), parallel, cast(ContentExtractor, None),
                          RunLimits(), lambda: 5,
                          strategy="parallel")
    result = retrieval.find(state)
    assert set(parallel.queries) == {"rail notice date", "rail notice cause"}
    assert retrieval.search_count == 2 and result["hits"][0]["subquestion_ids"] == ["cause", "date"]

    broad = Search()
    retrieval = Retrieval(cast(ResearchStore, Store()), uuid4(), uuid4(), broad, cast(ContentExtractor, None),
                          RunLimits(), lambda: 5,
                          strategy="broad")
    result = retrieval.find(state)
    assert broad.queries == ["When and why did service stop?"]
    assert retrieval.search_count == 1 and result["hits"][0]["subquestion_ids"] == ["cause", "date"]
