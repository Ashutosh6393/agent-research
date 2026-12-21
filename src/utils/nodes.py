from collections.abc import Mapping
from functools import cache

from dotenv import load_dotenv
from langchain.messages import HumanMessage, SystemMessage
from langchain_core.messages import get_buffer_string
from langchain_tavily import TavilySearch
from langgraph.types import interrupt

from src.utils.model import llm
from src.utils.objects import Analyst, Perspectives
from src.utils.prompts import (
    analyst_instructions,
    answer_instructions,
    intro_conclusion_instructions,
    question_instructions,
    report_writer_instructions,
    search_instructions,
    section_writer_instructions,
)
from src.utils.states import (
    GenerateAnalystsState,
    InterviewState,
    ResearchGraphState,
    SearchQuery,
    parse_model,
)

# nodes
def create_analysts(state: Mapping[str, object], *, model=None):
    """Create analysts"""

    topic = state.get("topic")
    if not isinstance(topic, str):
        raise ValueError("topic must be text")
    topic = topic.strip()
    if not topic:
        raise ValueError("topic must not be blank")
    if len(topic) > 500:
        raise ValueError("topic must be at most 500 characters")

    max_analysts = state.get("max_analysts")
    if type(max_analysts) is not int or not 1 <= max_analysts <= 5:
        raise ValueError("max_analysts must be a whole number from 1 through 5")
    human_analyst_feedback = state.get("human_analyst_feedback", "")

    # Enforce structured output
    structured_llm = (llm() if model is None else model).with_structured_output(Perspectives)

    # System message
    system_message = analyst_instructions.format(
        topic=topic,
        human_analyst_feedback=human_analyst_feedback,
        max_analysts=max_analysts,
    )

    # Generate question
    analysts = parse_model(
        Perspectives,
        structured_llm.invoke(
            [SystemMessage(content=system_message)]
            + [HumanMessage(content="Generate the set of analysts.")]
        ),
    )

    # Write the list of analysis to state
    return {"topic": topic, "analysts": analysts.analysts}


def human_feedback(state: GenerateAnalystsState):
    feedback = interrupt(
        {
            "question": "Are these analysts okay?",
            "analysts": [
                analyst.model_dump() if hasattr(analyst, "model_dump") else analyst
                for analyst in state.get("analysts", [])
            ],
            "instructions": "Return feedback to regenerate analysts, or return empty/perfect/continue to approve.",
        }
    )

    if feedback is None:
        return {"human_analyst_feedback": None}

    if isinstance(feedback, str):
        feedback = feedback.strip()

        if feedback == "":
            return {"human_analyst_feedback": None}

        if feedback.lower() in {"perfect", "continue", "approved", "yes"}:
            return {"human_analyst_feedback": None}

        return {"human_analyst_feedback": feedback}

    return {"human_analyst_feedback": None}


def human_feedback_update(state: GenerateAnalystsState):
    """Read human feedback from the current state."""
    return {"human_analyst_feedback": state.get("human_analyst_feedback")}


def dummy(state: GenerateAnalystsState):
    """No-op node that should be interrupted on"""
    pass


def generate_question(state: InterviewState, *, model=None):
    """Node to generate a question"""

    # Get state
    analyst = state["analyst"]
    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)
    messages = state["messages"]

    # Generate question
    system_message = question_instructions.format(goals=analyst.persona)
    question = (llm() if model is None else model).invoke([SystemMessage(content=system_message)] + messages)

    # Write messages to state
    return {"messages": [question]}


def save_interview(state: InterviewState):
    """Save interviews"""

    # Get messages
    messages = state["messages"]

    # Convert interview to a string
    interview = get_buffer_string(messages)

    # Save to interviews key
    return {"interview": interview}


def write_section(state: InterviewState, *, model=None):
    """Node to answer a question"""
    # Get state
    interview = state["interview"]
    context = state["context"]
    analyst = state["analyst"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    # Write section using either the gathered source docs from interview (context) or the interview itself (interview)
    system_message = section_writer_instructions.format(focus=analyst.description)
    section = (llm() if model is None else model).invoke(
        [SystemMessage(content=system_message)]
        + [HumanMessage(content=f"Use this source to write your section: {context}")]
    )

    # Append it to state
    return {"sections": [section.content]}


def generate_answer(state: InterviewState, *, model=None):
    """Node to answer a question"""

    # Get state
    analyst = state["analyst"]
    messages = state["messages"]
    context = state["context"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    # Answer question
    system_message = answer_instructions.format(goals=analyst.persona, context=context)
    answer = (llm() if model is None else model).invoke([SystemMessage(content=system_message)] + messages)

    # Name the message as coming from the expert
    answer.name = "expert"

    # Append it to state
    return {"messages": [answer]}


@cache
def tavily_search():
    load_dotenv()
    return TavilySearch(max_results=3)

search_instructions_system_message = SystemMessage(content=search_instructions)


# node
def search_web(state: InterviewState, *, model=None, search=None):
    """Retrieve docs from web search"""

    # Search query
    structured_llm = (llm() if model is None else model).with_structured_output(SearchQuery)
    search_query = parse_model(
        SearchQuery,
        structured_llm.invoke(
            [search_instructions_system_message] + state["messages"]
        ),
    )

    search_history = state.get("search_history", [])
    query_key = " ".join(search_query.search_query.casefold().split())
    if query_key in search_history:
        return {"stop_reason": "repeated_search"}

    # Search
    data = (tavily_search() if search is None else search).invoke({"query": search_query.search_query})
    search_docs = data.get("results", data)

    # Format
    formatted_search_docs = "\n\n---\n\n".join(
        [
            f'<Document href="{doc["url"]}"/>\n{doc["content"]}\n</Document>'
            for doc in search_docs
        ]
    )

    return {"context": [formatted_search_docs], "search_history": [*search_history, query_key]}


def search_web2(state: InterviewState, *, model=None, search=None):
    return search_web(state, model=model, search=search)


def write_report(state: ResearchGraphState, *, model=None):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report
    system_message = report_writer_instructions.format(
        topic=topic, context=formatted_str_sections
    )
    report = (llm() if model is None else model).invoke(
        [SystemMessage(content=system_message)]
        + [HumanMessage(content=f"Write a report based upon these memos.")]
    )
    return {"content": report.content}


def write_introduction(state: ResearchGraphState, *, model=None):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report

    instructions = intro_conclusion_instructions.format(
        topic=topic, formatted_str_sections=formatted_str_sections
    )
    intro = (llm() if model is None else model).invoke(
        [SystemMessage(content=instructions)]
        + [HumanMessage(content="Write the report introduction")]
    )
    return {"introduction": intro.content}


def write_conclusion(state: ResearchGraphState, *, model=None):

    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report

    instructions = intro_conclusion_instructions.format(
        topic=topic, formatted_str_sections=formatted_str_sections
    )
    conclusion = (llm() if model is None else model).invoke(
        [SystemMessage(content=instructions)]
        + [HumanMessage(content="Write the report conclusion")]
    )
    return {"conclusion": conclusion.content}


def finalize_report(state: ResearchGraphState):
    """The is the "reduce" step where we gather all the sections, combine them, and reflect on them to write the intro/conclusion"""
    # Save full final report
    content = state["content"]
    if content.startswith("## Insights"):
        content = content.removeprefix("## Insights").lstrip()
    if "## Sources" in content:
        try:
            content, sources = content.split("\n## Sources\n")
        except ValueError:
            sources = None
    else:
        sources = None

    final_report = (
        state["introduction"]
        + "\n\n---\n\n"
        + content
        + "\n\n---\n\n"
        + state["conclusion"]
    )
    if sources is not None:
        final_report += "\n\n## Sources\n" + sources
    return {"final_report": final_report}
