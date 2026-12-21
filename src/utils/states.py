import operator
from typing import Annotated, Any, NotRequired, TypedDict

from langgraph.graph import MessagesState, StateGraph
from pydantic import BaseModel, Field

from src.utils.limits import BudgetState, Usage
from src.utils.evidence import Source
from src.utils.objects import Analyst


class GenerateAnalystsState(TypedDict):
    topic: str  # Research topic
    max_analysts: int  # Number of analysts
    human_analyst_feedback: NotRequired[str | None]  # Human feedback
    analysts: NotRequired[list[Analyst]]  # Analyst asking questions
    budget: NotRequired[BudgetState]
    review_remaining: NotRequired[float]
    revision_count: NotRequired[int]
    stop_reason: NotRequired[str]
    status: NotRequired[str]


class InterviewSearchInput(MessagesState):
    search_history: NotRequired[list[str]]
    skipped_rows: NotRequired[int]
    sources: NotRequired[list[Source]]
    branch_id: NotRequired[int]


class InterviewState(InterviewSearchInput):
    max_num_turns: int  # Number turns of conversation
    context: Annotated[list, operator.add]  # Source docs
    analyst: Analyst  # Analyst asking questions
    interview: str  # Interview transcript
    sections: list  # Completed draft sections
    search_status: NotRequired[str]
    stop_reason: NotRequired[str]
    budget: NotRequired[BudgetState]
    turn_count: NotRequired[int]


class SearchQuery(BaseModel):
    search_query: str = Field(description="Search query for retrieval.")


class ResearchGraphState(GenerateAnalystsState):
    sections: Annotated[list, operator.add]  # Send() API key
    final_report: str  # Final report
    sources: NotRequired[list[Source]]
    claims: NotRequired[list]
    verdicts: NotRequired[list]
    search_statuses: NotRequired[list[str]]
    branch_results: Annotated[list, operator.add]
    interview_plans: NotRequired[list]
    run_usage: NotRequired[Usage]
    skipped_reason: NotRequired[str]


def state_graph(schema: type[Any]) -> StateGraph:
    """TypedDict is a valid LangGraph schema; pyrefly will not treat it as StateLike."""
    return StateGraph(schema)


def parse_model[T: BaseModel](schema: type[T], value: object) -> T:
    if isinstance(value, schema):
        return value
    if isinstance(value, dict):
        return schema.model_validate(value)
    raise TypeError(f"Expected {schema.__name__}, got {type(value).__name__}")
