import logging
from collections.abc import Callable, Hashable, Mapping
from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer

from agent_research.observability.runtime import observer
from .state import ResearchState

logger = logging.getLogger(__name__)


def build_graph(steps: Mapping[str, Callable[[ResearchState], dict[str, Any]]], clock: Callable[[], float], *,
                checkpointer: Checkpointer = None, interrupt_before: list[str] | None = None):
    graph = StateGraph(ResearchState)  # type: ignore[bad-specialization]
    for name, step in steps.items():
        graph.add_node(name, _logged_step(name, step, clock))
    graph.add_edge(START, "plan")
    if "act" in steps:
        reviewed = "assess" in steps
        graph.add_edge("plan", "act")
        after_act: dict[Hashable, str] = {"act": "act", "synthesize": "synthesize", "verify": "verify"}
        targets = {**after_act, "assess": "assess"} if reviewed else after_act
        graph.add_conditional_edges("act", partial(_next_action_step, reviewed=reviewed), targets)
        if reviewed:
            graph.add_conditional_edges("assess", partial(_next_action_step, reviewed=False), after_act)
        graph.add_conditional_edges("verify", _after_report_check, {"synthesize": "synthesize", "act": "act", END: END})
    else:
        _add_search_steps(graph, reviewed="assess" in steps)
        graph.add_edge("verify", END)
    graph.add_edge("synthesize", "verify")
    return graph.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)


def _add_search_steps(graph: StateGraph, *, reviewed: bool) -> None:
    graph.add_edge("plan", "search")
    graph.add_edge("search", "extract")
    if reviewed:
        graph.add_edge("extract", "assess")
        graph.add_conditional_edges("assess", _next_quality_step,
                                    {"search": "search", "synthesize": "synthesize", "verify": "verify"})
    else:
        graph.add_conditional_edges("extract", _evidence_route, {"synthesize": "synthesize", "verify": "verify"})


def _next_action_step(state: ResearchState, *, reviewed: bool) -> str:
    step = state.get("next_step", "finish")
    if step == "act":
        return "act"
    return "assess" if step == "review" and reviewed else _evidence_route(state)


def _after_report_check(state: ResearchState) -> str:
    return {"revise": "synthesize", "act": "act"}.get(state.get("next_step", "finish"), END)


def _evidence_route(state: ResearchState) -> str:
    return "synthesize" if state["evidence"] else "verify"


def _next_quality_step(state: ResearchState) -> str:
    return "search" if state.get("queries") else _evidence_route(state)


def _logged_step(name: str, step: Callable, clock: Callable[[], float]):
    def run(state: ResearchState) -> dict:
        started = clock()
        outcome = "completed"
        try:
            with observer().span(f"research.{name}", execution_id=state["execution_id"], job_id=state["job_id"]) as span:
                result = step(state)
                span.set(outcome="completed")
                return result
        except Exception:
            outcome = "stopped"
            raise
        finally:
            logger.info("research_step execution=%s step=%s outcome=%s duration_ms=%d",
                        state["execution_id"], name, outcome, (clock() - started) * 1000)
    return run
