from collections.abc import Mapping
from functools import cache

from dotenv import load_dotenv
from langchain.messages import HumanMessage, SystemMessage
from langchain_core.messages import get_buffer_string
from langchain_tavily import TavilySearch
from langgraph.types import interrupt

from src.utils.evidence import clean_query, collect_sources
from src.utils.limits import LimitReached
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

def model_reply(messages, *, model, budget, schema=None):
    if budget is None:
        client = llm() if model is None else model
        return (client.with_structured_output(schema) if schema else client).invoke(messages)

    def invoke(prompt, timeout, max_tokens):
        client = llm(timeout=timeout, max_tokens=max_tokens) if model is None else model
        if schema:
            if model is None:
                client = client.with_structured_output(schema, include_raw=True)
            else:
                client = client.with_structured_output(schema)
        return client.invoke(prompt)

    result = budget.model_call(invoke, messages)
    if schema and isinstance(result, dict) and "raw" in result:
        if result.get("parsing_error"):
            raise LimitReached("model_failed")
        return result["parsed"]
    return result


def evidence_reply(render, evidence, *, model, budget):
    messages = render(evidence) if budget is None else budget.fit_prompt([], render, evidence)
    return model_reply(messages, model=model, budget=budget)


def create_analysts(state: Mapping[str, object], *, model=None, budget=None):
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

    # System message
    system_message = analyst_instructions.format(
        topic=topic,
        human_analyst_feedback=human_analyst_feedback,
        max_analysts=max_analysts,
    )

    # Generate question
    analysts = parse_model(
        Perspectives,
        model_reply([SystemMessage(content=system_message), HumanMessage(content="Generate the set of analysts.")],
                    model=model, budget=budget, schema=Perspectives),
    )

    # Write the list of analysis to state
    changes = {"topic": topic, "analysts": analysts.analysts[:max_analysts]}
    if budget is not None and not analysts.analysts:
        return {**changes, "stop_reason": "no_analysts"}
    return changes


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


def generate_question(state: InterviewState, *, model=None, budget=None):
    """Node to generate a question"""

    # Get state
    analyst = state["analyst"]
    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)
    messages = state["messages"]

    # Generate question
    system_message = question_instructions.format(goals=analyst.persona)
    question = model_reply([SystemMessage(content=system_message)] + messages, model=model, budget=budget)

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


def write_section(state: InterviewState, *, model=None, budget=None):
    """Node to answer a question"""
    # Get state
    context = state.get("context", [])
    analyst = state["analyst"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    # Write section using either the gathered source docs from interview (context) or the interview itself (interview)
    system_message = section_writer_instructions.format(focus=analyst.description)
    def render(excerpts):
        return [SystemMessage(content=system_message),
                HumanMessage(content=f"Use this source to write your section: {excerpts}")]

    section = evidence_reply(render, "\n\n".join(context), model=model, budget=budget)

    # Append it to state
    return {"sections": [section.content]}


def generate_answer(state: InterviewState, *, model=None, budget=None):
    """Node to answer a question"""

    # Get state
    analyst = state["analyst"]
    messages = state["messages"]
    context = state["context"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    # Answer question
    def render(excerpts):
        return [SystemMessage(content=answer_instructions.format(goals=analyst.persona, context=excerpts))] + messages

    answer = evidence_reply(render, "\n\n".join(context), model=model, budget=budget)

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
def search_web(state: InterviewState, *, model=None, search=None, budget=None):
    """Retrieve docs from web search"""

    # Search query
    search_query = parse_model(
        SearchQuery,
        model_reply([search_instructions_system_message] + state["messages"], model=model,
                    budget=budget, schema=SearchQuery),
    )

    query = clean_query(search_query.search_query)
    if query is None:
        return {"stop_reason": "invalid_query", "search_status": "invalid_query"}

    search_history = state.get("search_history", [])
    query_key = " ".join(query.casefold().split())
    if query_key in search_history:
        return {"stop_reason": "repeated_search"}

    search_history = [*search_history, query_key]

    def invoke():
        return (tavily_search() if search is None else search).invoke({"query": query})

    try:
        data = invoke() if budget is None else budget.search_call(invoke)
    except LimitReached as error:
        return {"stop_reason": str(error), "search_status": str(error), "search_history": search_history}
    search_docs = data.get("results") if isinstance(data, dict) else data
    if not isinstance(search_docs, list):
        return {"stop_reason": "search_failed", "search_status": "search_failed", "search_history": search_history}

    sources, documents, skipped = collect_sources(search_docs, state.get("sources", []), state.get("branch_id", 0))
    status = "no_results" if not search_docs else "no_usable_sources" if skipped == len(search_docs) else "ok"
    return {"context": documents, "sources": sources, "search_history": search_history,
            "search_status": status, "skipped_rows": state.get("skipped_rows", 0) + skipped}


def search_web2(state: InterviewState, *, model=None, search=None):
    return search_web(state, model=model, search=search)


def write_report(state: ResearchGraphState, *, model=None, budget=None):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report
    def render(sections):
        return [SystemMessage(content=report_writer_instructions.format(topic=topic, context=sections)),
                HumanMessage(content="Write a report based upon these memos.")]

    report = evidence_reply(render, formatted_str_sections, model=model, budget=budget)
    return {"content": report.content}


def report_bookend(state: ResearchGraphState, *, part, model, budget):
    def render(sections):
        instructions = intro_conclusion_instructions.format(topic=state["topic"], formatted_str_sections=sections)
        return [SystemMessage(content=instructions), HumanMessage(content=f"Write the report {part}")]

    reply = evidence_reply(render, "\n\n".join(state["sections"]), model=model, budget=budget)
    return {part: reply.content}


def write_introduction(state: ResearchGraphState, *, model=None, budget=None):
    return report_bookend(state, part="introduction", model=model, budget=budget)


def write_conclusion(state: ResearchGraphState, *, model=None, budget=None):
    return report_bookend(state, part="conclusion", model=model, budget=budget)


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
