from concurrent.futures import Future
from contextvars import copy_context
from dataclasses import dataclass
from math import isfinite
from threading import Thread
from time import monotonic
from typing import Literal, NotRequired, TypedDict


class Usage(TypedDict):
    model_calls: int
    search_calls: int
    prompt_bytes: int
    output_tokens: int


class BudgetState(TypedDict):
    capacity: Usage
    used: Usage
    deadline: float
    provider: NotRequired[Literal["openai"]]


def empty_usage() -> Usage:
    return Usage(model_calls=0, search_calls=0, prompt_bytes=0, output_tokens=0)


@dataclass(frozen=True)
class RunLimits:
    revision_rounds: int = 2
    interview_turns: int = 2
    model_calls: int = 48
    search_calls: int = 10
    active_seconds: float = 120
    call_seconds: float = 30
    prompt_bytes: int = 12000
    total_prompt_bytes: int = 120000
    output_tokens: int = 16000
    reply_tokens: int = 384

    def __post_init__(self):
        for name in ("revision_rounds", "interview_turns", "model_calls", "search_calls", "prompt_bytes",
                     "total_prompt_bytes", "output_tokens", "reply_tokens"):
            value = getattr(self, name)
            minimum = 1 if name == "reply_tokens" else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be a whole number of at least {minimum}")
        if not isfinite(self.active_seconds) or self.active_seconds < 0:
            raise ValueError("active_seconds must be finite and nonnegative")
        if not isfinite(self.call_seconds) or self.call_seconds <= 0:
            raise ValueError("call_seconds must be finite and positive")

    def capacity(self) -> Usage:
        return Usage(model_calls=self.model_calls, search_calls=self.search_calls,
                     prompt_bytes=self.total_prompt_bytes, output_tokens=self.output_tokens)


class LimitReached(Exception):
    """A safe reason for stopping work before or during a provider call."""


def message_bytes(message) -> int:
    content = message.content
    return len((content if isinstance(content, str) else str(content)).encode("utf-8"))


class Budget:
    def __init__(self, state: BudgetState, limits: RunLimits, clock, *, task="model"):
        self.state: BudgetState = {**state, "used": state["used"].copy()}
        self.limits = limits
        self.clock = clock
        self.task = task

    def check_time(self) -> float:
        remaining = self.state["deadline"] - self.clock()
        if remaining <= 0:
            raise LimitReached("deadline")
        return remaining

    @property
    def prompt_room(self) -> int:
        return min(self.limits.prompt_bytes, self.state["capacity"]["prompt_bytes"] - self.state["used"]["prompt_bytes"])

    @property
    def output_room(self) -> int:
        return min(self.limits.reply_tokens, self.state["capacity"]["output_tokens"] - self.state["used"]["output_tokens"])

    def fit_prompt(self, messages, render=None, evidence="", keep_tail=1):
        # Keep the first instruction and newest message. Drop older history first.
        messages = list(messages)
        if render is not None:
            messages = render(evidence)
        size = sum(map(message_bytes, messages))
        removed = 0
        while size > self.prompt_room and len(messages) > 1 + keep_tail:
            size -= message_bytes(messages.pop(1))
            removed += 1
        if size > self.prompt_room and render is not None:
            # Measure the fixed parts of the same prompt before making room for excerpts.
            blank = render("")
            del blank[1:1 + removed]
            room = max(0, self.prompt_room - sum(map(message_bytes, blank)))
            clipped = evidence.encode("utf-8")[:room].decode("utf-8", errors="ignore")
            messages = render(clipped)
            del messages[1:1 + removed]
        if sum(map(message_bytes, messages)) > self.prompt_room:
            raise LimitReached("prompt_limit")
        return messages

    def model_call(self, invoke, messages, *, fixed_output=None, call_deadline=None):
        remaining = self.check_time()
        if call_deadline is not None:
            remaining = min(remaining, call_deadline - self.clock())
            if remaining <= 0:
                raise LimitReached("model_timeout")
        used, capacity = self.state["used"], self.state["capacity"]
        if used["model_calls"] >= capacity["model_calls"]:
            raise LimitReached("model_limit")
        output_room = self.output_room
        requested = output_room if fixed_output is None else fixed_output
        if requested <= 0 or requested > output_room:
            raise LimitReached("output_limit")
        if fixed_output is None:
            messages = self.fit_prompt(messages)
        prompt_size = sum(map(message_bytes, messages))
        if prompt_size > self.prompt_room:
            raise LimitReached("prompt_limit")
        used["model_calls"] += 1
        used["prompt_bytes"] += prompt_size
        used["output_tokens"] += requested
        timeout = min(remaining, self.limits.call_seconds)
        result = self.wait_for(lambda: invoke(messages, timeout, requested), timeout, "model")
        if call_deadline is not None and self.clock() >= call_deadline:
            raise LimitReached("model_timeout")
        raw = result.get("raw") if isinstance(result, dict) else result
        metadata = getattr(raw, "usage_metadata", None)
        actual = metadata.get("output_tokens") if isinstance(metadata, dict) else None
        if type(actual) is int and actual >= 0:
            used["output_tokens"] += actual - requested
        return result

    def search_call(self, invoke):
        remaining = self.check_time()
        used = self.state["used"]
        if used["search_calls"] >= self.state["capacity"]["search_calls"]:
            raise LimitReached("search_limit")
        used["search_calls"] += 1
        return self.wait_for(invoke, min(remaining, self.limits.call_seconds), "search")

    def wait_for(self, invoke, timeout, kind):
        result = Future()
        context = copy_context()

        def run():
            try:
                result.set_result(context.run(invoke))
            except BaseException as error:
                result.set_exception(error)

        # A late provider result has no reference to this node's state or counters.
        Thread(target=run, daemon=True).start()
        try:
            value = result.result(timeout=timeout)
        except TimeoutError:
            self.check_time()
            raise LimitReached(f"{kind}_timeout") from None
        except AssertionError:
            raise
        except Exception:
            self.check_time()
            raise LimitReached(f"{kind}_failed") from None
        self.check_time()
        return value


def start_budget(_state, *, limits, clock=monotonic):
    return {"budget": BudgetState(capacity=limits.capacity(), used=empty_usage(), deadline=clock() + limits.active_seconds)}


def pause_budget(state, *, clock):
    remaining = state["budget"]["deadline"] - clock()
    if remaining <= 0:
        return {"stop_reason": "deadline"}
    return {"review_remaining": remaining}


def resume_budget(state, *, limits, clock):
    remaining = state["review_remaining"]
    changes = {"budget": {**state["budget"], "deadline": clock() + remaining}}
    if remaining <= 0:
        return {**changes, "stop_reason": "deadline"}
    if state.get("human_analyst_feedback"):
        revisions = state.get("revision_count", 0) + 1
        return {**changes, "revision_count": revisions,
                **({"stop_reason": "revision_limit"} if revisions > limits.revision_rounds else {})}
    return changes


def limited_node(state, *, node, limits, clock, allow_repeated=False, **kwargs):
    reason = state.get("stop_reason")
    if reason and not (allow_repeated and reason == "repeated_search" and state.get("context")):
        return {}
    budget = Budget(state["budget"], limits, clock, task=node.__name__)
    try:
        changes = node(state, budget=budget, **kwargs)
    except LimitReached as error:
        changes = {"stop_reason": reason or str(error)}
    return {**changes, "budget": budget.state}
