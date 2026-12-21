from functools import partial
from time import monotonic

from langgraph.graph import END, START

from src.utils.edges import route_messages
from src.utils.limits import RunLimits, limited_node, start_budget
from src.utils.nodes import (
    generate_answer,
    generate_question,
    save_interview,
    search_web,
    write_section,
)
from src.utils.states import InterviewState, state_graph

def initialize_interview(state, *, limits, clock):
    changes = {} if "budget" in state else start_budget(state, limits=limits, clock=clock)
    turns = min(state.get("max_num_turns", limits.interview_turns), limits.interview_turns)
    if turns <= 0:
        return {**changes, "stop_reason": "turn_limit", "max_num_turns": turns, "turn_count": 0}
    return {**changes, "max_num_turns": turns, "turn_count": 0}


def ask_question(state, *, model, limits, clock):
    if state.get("stop_reason"):
        return {}
    result = limited_node(state, node=generate_question, limits=limits, clock=clock, model=model)
    return {**result, "turn_count": state["turn_count"] + 1}


def build_interview_graph(*, model=None, search=None, limits=RunLimits(), clock=monotonic):
    builder = state_graph(InterviewState)
    limit = partial(limited_node, model=model, limits=limits, clock=clock)
    builder.add_node("initialize_interview", partial(initialize_interview, limits=limits, clock=clock))
    builder.add_node("ask_question", partial(ask_question, model=model, limits=limits, clock=clock))
    builder.add_node("search_web", partial(limit, node=search_web, search=search))
    builder.add_node("answer_question", partial(limit, node=generate_answer))
    builder.add_node("save_interview", save_interview)
    builder.add_node("write_section", partial(limit, node=write_section, allow_repeated=True))

    builder.add_edge(START, "initialize_interview")
    builder.add_edge("initialize_interview", "ask_question")
    for current, following in (("ask_question", "search_web"), ("search_web", "answer_question")):
        builder.add_conditional_edges(current, lambda state: bool(state.get("stop_reason")),
                                      {True: "save_interview", False: following})
    builder.add_conditional_edges("answer_question", route_messages, ["ask_question", "save_interview"])
    builder.add_edge("save_interview", "write_section")
    builder.add_edge("write_section", END)
    return builder


interview_builder = build_interview_graph()
question_answer_graph = interview_builder.compile()
