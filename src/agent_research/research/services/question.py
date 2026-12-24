import json
import logging
import re
from dataclasses import dataclass, field
from decimal import Decimal

from agent_research.llm.router import ModelRouter, RouteEvent
from agent_research.reliability.budget import RunBudget
from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.reliability.journal import PriorAttempt
from agent_research.research.schemas import ModelUsage, ResearchRequest
from agent_research.research.schemas.question import QuestionReply

logger = logging.getLogger(__name__)

ANSWER_SECONDS = 20
ANSWER_TOKENS = 600
# Broad on purpose. A slower researched answer is safer than a stale or uncited one.
RESEARCH_WORDING = re.compile(
    r"\b(?:today|tonight|yesterday|tomorrow|now|current(?:ly)?|latest|newest|recent(?:ly)?|news|updated?|so far|as of"
    r"|(?:this|last|next) (?:week|month|quarter|year)|prices?|weather|forecast|20[2-9]\d"
    r"|cit(?:e|es|ed|ing|ations?)|sources?|references?|evidence|according to|stud(?:y|ies)|links?|fact.?check"
    r"|internal|confidential|(?:our|my) (?:own )?(?:company|team|organi[sz]ation|policy|policies|documents?|files?|reports?))\b",
    re.IGNORECASE,
)
LINK = re.compile(r"https?://|www\.", re.IGNORECASE)
INSTRUCTION = (
    "Answer the question in a few short sentences from stable, widely known facts. "
    "Set time_sensitive if the answer may have changed or depends on the date. "
    "Set disputed if informed people disagree. "
    "Set needs_sources if the reader would need to check a source, or if you are unsure of any fact. "
    "Set unclear if the question can be read in more than one way. "
    "If any flag is true, leave the answer empty. Never include links or citations."
)


@dataclass
class QuestionResult:
    """An empty answer means the question goes to research."""

    answer: str | None = None
    attempts: list[PriorAttempt] = field(default_factory=list)

    @property
    def costs(self) -> list[Decimal | None]:
        """The cost of each call. None means the provider did not report one."""
        return [item.usage.cost_usd if item.usage is not None else None for item in self.attempts]


class QuestionStopped(ValueError):
    """The question got no answer and no job. Its calls may still have cost something."""

    route: str

    def __init__(self, result: QuestionResult):
        super().__init__(self.route)
        self.result = result


class BudgetTooLow(QuestionStopped):
    route = "budget_too_low"


class QuestionDeclined(QuestionStopped):
    route = "declined"


def needs_research(request: ResearchRequest) -> bool:
    return request.depth == "deep" or RESEARCH_WORDING.search(request.query) is not None


def usable_answer(reply: QuestionReply) -> str | None:
    answer = (reply.answer or "").strip()
    if (reply.time_sensitive or reply.disputed or reply.needs_sources or reply.unclear
            or not answer or LINK.search(answer)):
        return None
    return answer


def answer_question(router: ModelRouter, request: ResearchRequest) -> QuestionResult:
    if needs_research(request):
        return QuestionResult()
    task = json.dumps({"instruction": INSTRUCTION, "question": request.query})
    budget = RunBudget(request.max_budget_usd)
    attempts: dict[int, PriorAttempt] = {}

    def started(event: RouteEvent) -> None:
        if event.kind != "failure" and event.reserved_usd is not None:
            attempts[event.attempt] = PriorAttempt(event.provider, event.reserved_usd)

    def finished(usage: ModelUsage) -> None:
        current = attempts[usage.attempt]
        attempts[usage.attempt] = PriorAttempt(current.provider, current.reserved, usage)

    def result() -> QuestionResult:
        return QuestionResult(answer, [attempts[key] for key in sorted(attempts)])

    answer, outcome = None, "research"
    try:
        reply, _ = router.route(task, QuestionReply, deadline=router.retry.clock() + ANSWER_SECONDS, budget=budget,
                                output_tokens=ANSWER_TOKENS, observe=started, on_usage=finished)
        answer = usable_answer(reply)
        if answer is not None:
            outcome = "direct"
    except ProviderFailure as error:
        outcome = error.code.value
        if error.code == FailureCode.REFUSAL:
            raise QuestionDeclined(result()) from None
    finally:
        logger.info("question_routed outcome=%s attempts=%d", outcome, len(attempts))
    if answer is None:
        price = router.primary.estimate(task, ANSWER_TOKENS)
        if price is not None and request.max_budget_usd - budget.reserved < price:
            raise BudgetTooLow(result())
    return result()
