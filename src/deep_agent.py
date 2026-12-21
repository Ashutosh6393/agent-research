from functools import partial
from time import monotonic

from langchain.messages import HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START
from langgraph.types import Send

from src.answering_questions import build_interview_graph
from src.research.claims import join_claims, render_brief
from src.utils.limits import RunLimits, empty_usage, limited_node, pause_budget, resume_budget, start_budget
from src.utils.nodes import (
    create_analysts,
    human_feedback,
    review_claims,
)
from src.utils.states import ResearchGraphState, state_graph


def prepare_interviews(state, *, limits):
    budget = state["budget"]
    available = {key: budget["capacity"][key] - count for key, count in budget["used"].items()}
    # Leave the report steps space before splitting work among parallel branches.
    available["model_calls"] = max(0, available["model_calls"] - 1)
    available["output_tokens"] = max(0, available["output_tokens"] - limits.reply_tokens)
    available["prompt_bytes"] = max(0, available["prompt_bytes"] - limits.prompt_bytes)
    minimums = (("model_calls", 4, "model_limit"), ("search_calls", 1, "search_limit"),
                ("output_tokens", 4 * limits.reply_tokens, "output_limit"), ("prompt_bytes", 1, "prompt_limit"))
    analysts = state["analysts"]
    count = len(analysts)
    reason = None
    for key, cost, label in minimums:
        affordable = available[key] // cost
        if affordable < count:
            count, reason = affordable, label
    if count < 1:
        return {"interview_plans": [], "stop_reason": reason or "no_analysts"}

    plans = []
    for index, analyst in enumerate(analysts[:count]):
        capacity = {key: amount // count + (index < amount % count) for key, amount in available.items()}
        plans.append({"branch_id": index, "input": {
            "branch_id": index,
            "analyst": analyst,
            "messages": [HumanMessage(content=f"So you said you were writing an article on {state['topic']}?")],
            "budget": {**budget, "capacity": capacity, "used": empty_usage()},
        }})
    return {"interview_plans": plans, "skipped_reason": reason}


def send_interviews(state):
    return [Send("conduct_interview", plan) for plan in state["interview_plans"]] or "finish_run"


def conduct_interview(plan, *, interview):
    # Expose only completed sections and counters to the parent graph.
    try:
        result = interview.invoke(plan["input"], {"recursion_limit": 64})
        branch = {"sections": result.get("sections", []), "used": result["budget"]["used"],
                  "stop_reason": result.get("stop_reason"), "sources": result.get("sources", []),
                  "search_status": result.get("search_status"), "provider": result["budget"].get("provider")}
    except GraphRecursionError:
        branch = {"sections": [], "used": plan["input"]["budget"]["capacity"], "stop_reason": "graph_step_limit"}
    return {"branch_results": [{"branch_id": plan["branch_id"], **branch}]}


def join_interviews(state):
    used = state["budget"]["used"].copy()
    sections = []
    reason = None
    by_id = {result["branch_id"]: result for result in state["branch_results"]}
    branches = [by_id[index] for index in sorted(by_id)]
    for branch in branches:
        sections.extend(branch["sections"])
        for key, count in branch["used"].items():
            used[key] += count
        if branch["stop_reason"] and (reason is None or branch["stop_reason"] == "deadline"):
            reason = branch["stop_reason"]
    sources, claims = join_claims(branches)
    statuses = [branch["search_status"] for branch in branches if branch.get("search_status")]
    budget = {**state["budget"], "used": used}
    if any(branch.get("provider") == "openai" for branch in branches):
        budget["provider"] = "openai"
    return {"sections": sections, "sources": sources, "claims": claims, "search_statuses": statuses,
            "stop_reason": reason or state.get("skipped_reason"),
            "budget": budget, "interview_plans": []}


def finish_run(state):
    claims = state.get("claims", [])
    reason = state.get("stop_reason")
    usage = state["budget"]["used"]
    status = ("partial" if claims else "stopped") if reason else "complete"
    report = render_brief(state.get("topic", "Research brief"), state.get("sources", []), claims,
                          state.get("verdicts", []), state.get("search_statuses", []), stop_reason=reason)
    return {"status": status, "stop_reason": reason,
            "final_report": report, "run_usage": usage}


def after_review(state):
    if state.get("stop_reason"):
        return "finish_run"
    return "create_analysts" if state.get("human_analyst_feedback") else "prepare_interviews"


def build_research_graph(*, model=None, search=None, limits=RunLimits(), clock=monotonic):
    builder = state_graph(ResearchGraphState)
    limit = partial(limited_node, limits=limits, clock=clock, model=model)
    interview = build_interview_graph(model=model, search=search, limits=limits, clock=clock).compile(checkpointer=False)
    builder.add_node("start_budget", partial(start_budget, limits=limits, clock=clock))
    builder.add_node("create_analysts", partial(limit, node=create_analysts))
    builder.add_node("pause_budget", partial(pause_budget, clock=clock))
    builder.add_node("human_feedback", human_feedback)
    builder.add_node("resume_budget", partial(resume_budget, limits=limits, clock=clock))
    builder.add_node("prepare_interviews", partial(prepare_interviews, limits=limits))
    builder.add_node("conduct_interview", partial(conduct_interview, interview=interview))
    builder.add_node("join_interviews", join_interviews)
    builder.add_node("review_claims", partial(limit, node=review_claims))
    builder.add_node("finish_run", finish_run)

    builder.add_edge(START, "start_budget")
    builder.add_edge("start_budget", "create_analysts")
    builder.add_conditional_edges("create_analysts", lambda state: bool(state.get("stop_reason")),
                                  {True: "finish_run", False: "pause_budget"})
    builder.add_conditional_edges("pause_budget", lambda state: bool(state.get("stop_reason")),
                                  {True: "finish_run", False: "human_feedback"})
    builder.add_edge("human_feedback", "resume_budget")
    builder.add_conditional_edges("resume_budget", after_review, ["finish_run", "create_analysts", "prepare_interviews"])
    builder.add_conditional_edges("prepare_interviews", send_interviews, ["finish_run", "conduct_interview"])
    builder.add_edge("conduct_interview", "join_interviews")
    builder.add_conditional_edges("join_interviews", lambda state: bool(state.get("stop_reason") or not state.get("claims")),
                                  {True: "finish_run", False: "review_claims"})
    builder.add_edge("review_claims", "finish_run")
    builder.add_edge("finish_run", END)
    return builder


builder = build_research_graph()
graph = builder.compile()
