from functools import partial
from time import monotonic

from langgraph.graph import END, START

from src.utils.edges import should_continue
from src.utils.limits import RunLimits, limited_node, pause_budget, resume_budget, start_budget
from src.utils.nodes import create_analysts, human_feedback
from src.utils.states import GenerateAnalystsState, state_graph

def finish_preview(state):
    return {"status": "stopped" if state.get("stop_reason") else "complete"}


limits = RunLimits()
builder = state_graph(GenerateAnalystsState)
builder.add_node("start_budget", partial(start_budget, limits=limits, clock=monotonic))
builder.add_node("create_analysts", partial(limited_node, node=create_analysts, limits=limits, clock=monotonic))
builder.add_node("pause_budget", partial(pause_budget, clock=monotonic))
builder.add_node("human_feedback", human_feedback)
builder.add_node("resume_budget", partial(resume_budget, limits=limits, clock=monotonic))
builder.add_node("finish_preview", finish_preview)

builder.add_edge(START, "start_budget")
builder.add_edge("start_budget", "create_analysts")
builder.add_conditional_edges("create_analysts", lambda state: bool(state.get("stop_reason")),
                              {True: "finish_preview", False: "pause_budget"})
builder.add_conditional_edges("pause_budget", lambda state: bool(state.get("stop_reason")),
                              {True: "finish_preview", False: "human_feedback"})
builder.add_edge("human_feedback", "resume_budget")
builder.add_conditional_edges(
    "resume_budget", should_continue, {"create_analysts": "create_analysts", "dummy": "finish_preview"},
)
builder.add_edge("finish_preview", END)

graph = builder.compile()
