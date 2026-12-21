from typing import Literal

from langchain.messages import AIMessage

from src.utils.states import GenerateAnalystsState, InterviewState

# edges
def should_continue(
    state: GenerateAnalystsState,
) -> Literal["create_analysts", "dummy"]:
    """Return the next node to execute"""

    if state.get("stop_reason"):
        return "dummy"

    # Check if human feedback
    human_analyst_feedback = state.get("human_analyst_feedback", None)

    if human_analyst_feedback:
        if human_analyst_feedback == "perfect":
            return "dummy"
        return "create_analysts"

    # Otherwise end
    return "dummy"


def route_messages(state: InterviewState, name: str = "expert"):
    if state.get("stop_reason"):
        return "save_interview"
    """Route between question and answer"""

    # Get messages
    messages = state["messages"]
    max_num_turns = state.get("max_num_turns", 2)

    # Check the number of expert answers
    num_responses = len(
        [m for m in messages if isinstance(m, AIMessage) and m.name == name]
    )

    # End if expert has answered more than the max turns
    if state.get("turn_count", num_responses) >= max_num_turns:
        return "save_interview"

    # This router is run after each question - answer pair
    # Get the last question asked to check if it signals the end of discussion
    last_question = messages[-2]

    if "Thank you so much for your help" in last_question.content:
        return "save_interview"
    return "ask_question"
