from functools import partial

from langgraph.graph import END, START

from src.utils.edges import route_messages
from src.utils.nodes import (
    generate_answer,
    generate_question,
    save_interview,
    search_web,
    search_web2,
    write_section,
)
from src.utils.states import InterviewState, state_graph

def build_interview_graph(*, model=None, search=None):
    builder = state_graph(InterviewState)
    builder.add_node("ask_question", partial(generate_question, model=model))
    builder.add_node("search_web", partial(search_web, model=model, search=search))
    builder.add_node("search_web2", partial(search_web2, model=model, search=search))
    builder.add_node("answer_question", partial(generate_answer, model=model))
    builder.add_node("save_interview", save_interview)
    builder.add_node("write_section", partial(write_section, model=model))

    builder.add_edge(START, "ask_question")
    builder.add_edge("ask_question", "search_web")
    builder.add_edge("ask_question", "search_web2")
    builder.add_edge("search_web", "answer_question")
    builder.add_edge("search_web2", "answer_question")
    builder.add_conditional_edges("answer_question", route_messages, ["ask_question", "save_interview"])
    builder.add_edge("save_interview", "write_section")
    builder.add_edge("write_section", END)
    return builder


interview_builder = build_interview_graph()
question_answer_graph = interview_builder.compile()
