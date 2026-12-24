from typing import cast
from uuid import uuid4

import pytest

from agent_research.research.repositories import JobNotFound
from agent_research.research.interfaces import ContentExtractor, SearchProvider, StructuredModelProvider
from agent_research.research.services import ResearchStore


def test_owned_request_reaches_planner_only_after_validation():
    from agent_research.research.services.run import run_research

    owner, job = uuid4(), uuid4()

    class Store:
        def get_job(self, owner_id, job_id):
            assert (owner_id, job_id) == (owner, job)
            raise JobNotFound()

    class Provider:
        def __getattr__(self, name):
            pytest.fail(f"Provider was accessed before ownership was checked: {name}")

    with pytest.raises(JobNotFound, match="not_found"):
        run_research(owner, job, store=cast(ResearchStore, Store()), model=cast(StructuredModelProvider, Provider()),
                     search=cast(SearchProvider, Provider()), extractor=cast(ContentExtractor, Provider()))


def test_graph_can_resume_at_the_saved_step():
    from langgraph.checkpoint.memory import InMemorySaver

    from agent_research.agent.graph import build_graph

    calls = []

    def plan(_state):
        calls.append("plan")
        return {"plan": {"objective": "Rail notice"}}

    def search(state):
        assert state["plan"] == {"objective": "Rail notice"}
        calls.append("search")
        return {"hits": []}

    steps = {"plan": plan, "search": search, "extract": lambda _: {"evidence": []},
             "synthesize": lambda _: {}, "verify": lambda _: {"report": {"title": "Rail notice"}}}
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": "local-rail"}}
    first = build_graph(steps, lambda: 0, checkpointer=saver, interrupt_before=["search"])
    first.invoke({"format_version": 1, "job_id": "job", "execution_id": "local-rail",
                  "request": {"query": "Rail notice"}, "issues": []}, config)
    assert calls == ["plan"]
    fresh = build_graph(steps, lambda: 0, checkpointer=saver)
    result = fresh.invoke(None, config)
    assert calls == ["plan", "search"]
    assert result["report"] == {"title": "Rail notice"}


def test_action_steps_repeat_until_review_and_can_return():
    from agent_research.agent.graph import build_graph

    calls = []
    choices = iter(["act", "review", "finish"])
    reviews = iter(["act"])

    def step(name, reply):
        def run(state):
            calls.append(name)
            return reply(state)
        return run

    graph = build_graph({
        "plan": step("plan", lambda _: {"evidence": [{"content": "Fixed"}]}),
        "act": step("act", lambda _: {"next_step": next(choices)}),
        "assess": step("assess", lambda _: {"next_step": next(reviews)}),
        "synthesize": step("synthesize", lambda _: {}),
        "verify": step("verify", lambda _: {"report": {"title": "Fixed"}}),
    }, lambda: 0)
    result = graph.invoke({"format_version": 3, "job_id": "job", "execution_id": "local", "request": {}, "issues": []})
    assert calls == ["plan", "act", "act", "assess", "act", "synthesize", "verify"]
    assert result["report"] == {"title": "Fixed"}
