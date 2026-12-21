from functools import partial

from langgraph.graph import END, START

from src.answering_questions import build_interview_graph
from src.utils.edges import initiate_all_interviews
from src.utils.nodes import (
    create_analysts,
    finalize_report,
    human_feedback,
    write_conclusion,
    write_introduction,
    write_report,
)
from src.utils.states import ResearchGraphState, state_graph

def build_research_graph(*, model=None, search=None):
    builder = state_graph(ResearchGraphState)
    builder.add_node("create_analysts", partial(create_analysts, model=model))
    builder.add_node("human_feedback", human_feedback)
    builder.add_node("conduct_interview", build_interview_graph(model=model, search=search).compile())
    builder.add_node("write_report", partial(write_report, model=model))
    builder.add_node("write_introduction", partial(write_introduction, model=model))
    builder.add_node("write_conclusion", partial(write_conclusion, model=model))
    builder.add_node("finalize_report", finalize_report)

    builder.add_edge(START, "create_analysts")
    builder.add_edge("create_analysts", "human_feedback")
    builder.add_conditional_edges("human_feedback", initiate_all_interviews, ["create_analysts", "conduct_interview"])
    builder.add_edge("conduct_interview", "write_report")
    builder.add_edge("conduct_interview", "write_introduction")
    builder.add_edge("conduct_interview", "write_conclusion")
    builder.add_edge(["write_conclusion", "write_report", "write_introduction"], "finalize_report")
    builder.add_edge("finalize_report", END)
    return builder


builder = build_research_graph()
graph = builder.compile()
