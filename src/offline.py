"""Run the research graph with fixed provider replies and local events."""

import json
from dataclasses import dataclass
from time import monotonic
from uuid import uuid4

from langchain.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from langsmith import tracing_context

from src.deep_agent import build_research_graph
from src.offline_cases import CASES, OfflineCase
from src.offline_quality import check_brief
from src.research.evidence import clean_url
from src.utils.limits import RunLimits
from src.schemas.analysts import Analyst, Perspectives
from src.schemas.replies import ClaimBatch, VerdictBatch
from src.utils.states import SearchQuery


class OfflineRunError(Exception):
    """An offline run error with a label safe to show in the demo."""


class _SearchFailed(Exception):
    pass


@dataclass
class _FixedReply:
    value: object

    def invoke(self, _messages):
        return self.value


class _OfflineModel:
    def __init__(self, case, on_report):
        self.case = case
        self.on_report = on_report

    def with_structured_output(self, schema):
        if schema is Perspectives:
            return _FixedReply(Perspectives(analysts=[Analyst(
                name="Sample Analyst", affiliation="Sample Newsroom",
                role="Researcher", description="Check the sources for this story.",
            )]))
        if schema is SearchQuery:
            return _FixedReply(SearchQuery(search_query=self.case.topic))
        raise ValueError("Unknown offline reply format")

    def invoke(self, messages):
        instructions = messages[0].content
        request = messages[-1].content
        if instructions.startswith("You are an analyst tasked"):
            if self.case.expected_stop == "repeated_search":
                return AIMessage(content="What does the notice say?")
            return AIMessage(content="What can the evidence verify? Thank you so much for your help!")
        if instructions.startswith("You are an expert being interviewed"):
            return AIMessage(content="I reviewed the supplied source excerpts.")
        if instructions.startswith("You are an expert technical writer"):
            links = (clean_url(source.get("url")) for source in self.case.sources if source.get("content"))
            if any(link and link not in request for link in links):
                raise ValueError("Missing search results for the offline case")
            if self.case.claims:
                return AIMessage(content=json.dumps({"claims": self.case.claims}))
            return AIMessage(content=f"{self.case.brief_body}\n\n{self.case.filming_note}")
        if instructions.startswith("Review checked evidence"):
            self.on_report()
            return AIMessage(content=json.dumps({"verdicts": self.case.verdicts}))
        raise ValueError("Unknown offline model request")


class _OfflineSearch:
    def __init__(self, case, substitute):
        self.case = case
        self.substitute = substitute

    def invoke(self, request):
        if self.substitute is None:
            if request["query"] != self.case.topic:
                raise _SearchFailed
            return {"results": list(self.case.sources)}
        try:
            return self.substitute.invoke(request)
        except Exception:
            raise _SearchFailed from None


class _OfflineGateway:
    allow_openai = True

    def __init__(self, model, route_mode, record):
        self.model = model
        self.route_mode = route_mode
        self.record_route = record

    def invoke_route(self, provider, messages, *, schema, timeout, max_tokens):
        if schema is ClaimBatch and provider == "xai":
            # The sample exhausts credits only after it has collected evidence.
            return {"provider": provider, "error": "credits_exhausted", "detail": "private-provider-error"}
        if schema in (Perspectives, SearchQuery):
            output = self.model.with_structured_output(schema).invoke(messages)
        else:
            output = self.model.invoke(messages)
            if schema in (ClaimBatch, VerdictBatch):
                output = json.loads(output.content)
        return {"provider": provider, "output": output}


def run_offline_case(case: str | OfflineCase, *, event_output, clock=monotonic, search=None,
                     route_mode="xai-first") -> str:
    if isinstance(case, str):
        case = CASES[case]
    run_id = uuid4().hex
    start = clock()

    def emit(event, step, outcome, *, error_label=None, usage=None, **details):
        record = {
            "run_id": run_id,
            "step": step,
            "event": event,
            "elapsed_ms": round((clock() - start) * 1000),
            "outcome": outcome,
            **details,
        }
        if error_label is not None:
            record["error_label"] = error_label
        if usage is not None:
            record["usage"] = usage
        print(json.dumps(record), file=event_output, flush=True)

    def record_route(event, *, task, provider, reason, **details):
        outcome = "switched" if event == "model_switch" else "failed" if reason else "completed"
        emit(event, task, outcome, task=task, provider=provider, model=f"fixture-{provider}", reason=reason, **details)

    emit("start", "research", "running")
    error_label = "run_failed"
    limits = RunLimits()
    work_time = 0.0

    def on_report():
        nonlocal work_time
        if case.expected_stop == "deadline":
            work_time = limits.active_seconds + 1

    try:
        with tracing_context(enabled=False):
            # Only our analyst type is needed in this temporary checkpoint.
            serde = JsonPlusSerializer(allowed_msgpack_modules=[(Analyst.__module__, Analyst.__name__)])
            model = _OfflineModel(case, on_report)
            routed_model = _OfflineGateway(model, route_mode, record_route) if case.name == "xai-credit-switch" else model
            graph = build_research_graph(
                model=routed_model, search=_OfflineSearch(case, search),
                limits=limits, clock=(lambda: work_time) if case.expected_stop == "deadline" else monotonic,
            ).compile(checkpointer=InMemorySaver(serde=serde))
            config = {"configurable": {"thread_id": run_id}, "recursion_limit": 64}
            paused = graph.invoke({"topic": case.topic, "max_analysts": 1}, config)
            interrupts = paused.get("__interrupt__", ())
            if len(interrupts) != 1 or not interrupts[0].value.get("analysts"):
                raise OfflineRunError("review_missing")
            emit("pause", "human_feedback", "waiting")
            emit("resume", "human_feedback", "running")
            result = graph.invoke(Command(resume="approved"), config)
            if result.get("__interrupt__") or not result.get("final_report"):
                raise OfflineRunError("report_missing")
            report = result["final_report"]
            stop_reason = result.get("stop_reason")
            if stop_reason != case.expected_stop:
                raise OfflineRunError(stop_reason or "expected_stop_missing")
            if case.expected_stop:
                if result.get("status") != "partial" or any(source["url"] not in report for source in case.sources):
                    raise OfflineRunError("brief_checks_failed")
            elif check_brief(case.name, report):
                raise OfflineRunError("brief_checks_failed")
    except OfflineRunError as error:
        error_label = str(error)
    except _SearchFailed:
        error_label = "search_failed"
    except GraphRecursionError:
        error_label = "graph_step_limit"
    except Exception:
        pass
    else:
        emit("finish", "research", "partial" if case.expected_stop else "completed",
             error_label=case.expected_stop, usage=result.get("run_usage"))
        return report

    emit("failure", "research", "failed", error_label=error_label)
    raise OfflineRunError(f"{error_label} (run {run_id})")
